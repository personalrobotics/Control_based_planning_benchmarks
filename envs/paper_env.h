// IGHA* out-of-tree environment for the benchmark car models. Build it with -DIGHASTAR_ENV_HEADER='"paper_env.h"' and
// -DPAPER_MODEL=0 (kinematic), 1 (kinodynamic), or 2 (hovercraft).
//
// The rollouts treat the velocity limits are constraints, not clamps. A clamp is not
// time reversible (running an edge backward does not undo it), which Bi-IGHA*'s backward search needs; so an edge
// whose twist leaves [min_vel, max_vel] (and |omega| <= max_omega for the hovercraft) at any step is invalid.
// The kinematic model sets its speed from the control and had no clamp. Otherwise do not change their math.
// The config is the experiment_info dict of one problem (problems/<model>.json, scripts/run/build.py).
#pragma once

#include <torch/extension.h>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <memory>
#include <queue>
#include <unordered_set>
#include <vector>
#include <sched.h>
#include <boost/functional/hash.hpp>

#include "solve_2pbvp.h"
#include "reeds_shepp.h"

#define PAPER_KINEMATIC 0
#define PAPER_KINODYNAMIC 1
#define PAPER_HOVERCRAFT 2

#if PAPER_MODEL == PAPER_KINEMATIC
constexpr int n_dims = 3; // x, y, yaw
constexpr int n_cont = 2;
constexpr int hash_dims = 3;
#elif PAPER_MODEL == PAPER_KINODYNAMIC
constexpr int n_dims = 5; // x, y, yaw, vx, wz. wz is always 0, as in the original model
constexpr int n_cont = 2;
constexpr int hash_dims = 4;
#elif PAPER_MODEL == PAPER_HOVERCRAFT
constexpr int n_dims = 6; // x, y, yaw, vx_body, vy_body, omega
constexpr int n_cont = 3;
constexpr int hash_dims = 6;
#else
#error "Set -DPAPER_MODEL to 0 (kinematic), 1 (kinodynamic) or 2 (hovercraft)"
#endif

// Python int() truncates toward zero, so the cell is static_cast<int>, not
// round. A zero resolution means the original exact hash(pose) of the floats.
inline size_t calc_hash(float *pose, const float *resolution) {
  std::size_t hash_val = 0;
  for (int i = 0; i < hash_dims; ++i) {
    if (resolution[i] == 0.f) {
      float v = pose[i] == 0.f ? 0.f : pose[i]; // -0.0 == 0.0 in Python
      uint32_t bits;
      std::memcpy(&bits, &v, sizeof(bits));
      boost::hash_combine(hash_val, bits);
    } else {
      int cell = static_cast<int>(pose[i] / resolution[i]);
      // The original keys cells by hash((int, ...)); CPython hashes -1 as -2, so
      // cells -1 and -2 are one cell in the paper runs. Delete to separate them.
      if (cell == -1) {
        cell = -2;
      }
      boost::hash_combine(hash_val, std::hash<size_t>{}(cell));
    }
  }
  return hash_val;
}

#include "node.h"
#include "trajectory_export.h"

namespace paper {

// ---- The rollouts (macros became
// constants; tensor unpacking removed). ----
constexpr int x_index = 0;
constexpr int y_index = 1;
constexpr int yaw_index = 2;
constexpr int vx_index = 3;
constexpr int wz_index = 4;
constexpr int st_index = 0;
constexpr int th_index = 1;
constexpr float GRAVITY = 9.81f;
constexpr int hc_x_index = 0;
constexpr int hc_y_index = 1;
constexpr int hc_yaw_index = 2;
constexpr int hc_vx_index = 3;
constexpr int hc_vy_index = 4;
constexpr int hc_omega_index = 5;
constexpr int hc_ax_index = 0;
constexpr int hc_ay_index = 1;
constexpr int hc_alpha_index = 2;

inline float nan_to_num(float x, float replace) {
    return (std::isnan(x) || std::isinf(x)) ? replace : x;
}

inline float clamp(float x, float lower, float upper) {
    return std::min(std::max(x, lower), upper);
}

inline float map_to_elev(float x, float y, const float* elev, int map_size_px, float res_inv) {
    int img_X = clamp(static_cast<int>((x * res_inv)), 0, map_size_px - 1);
    int img_Y = clamp(static_cast<int>((y * res_inv)), 0, map_size_px - 1);
    return elev[img_Y * map_size_px + img_X];
}

inline void get_footprint_z(float* fl, float* fr, float* bl, float* br, float& z,
                     float x, float y, float cy, float sy,
                     const float* elev, int map_size_px, float res_inv,
                     float car_l2, float car_w2) {
    fl[0] = car_l2 * cy - car_w2 * sy + x;
    fl[1] = car_l2 * sy + car_w2 * cy + y;

    fr[0] = car_l2 * cy - (-1) * car_w2 * sy + x;
    fr[1] = car_l2 * sy + (-1) * car_w2 * cy + y;

    bl[0] = (-1) * car_l2 * cy - car_w2 * sy + x;
    bl[1] = (-1) * car_l2 * sy + car_w2 * cy + y;

    br[0] = (-1) * car_l2 * cy - (-1) * car_w2 * sy + x;
    br[1] = (-1) * car_l2 * sy + (-1) * car_w2 * cy + y;

    float z_cent = map_to_elev(0, 0, elev, map_size_px, res_inv);
    z = map_to_elev(x, y, elev, map_size_px, res_inv) - z_cent;

    fl[2] = map_to_elev(fl[0], fl[1], elev, map_size_px, res_inv) - z_cent;
    fr[2] = map_to_elev(fr[0], fr[1], elev, map_size_px, res_inv) - z_cent;
    bl[2] = map_to_elev(bl[0], bl[1], elev, map_size_px, res_inv) - z_cent;
    br[2] = map_to_elev(br[0], br[1], elev, map_size_px, res_inv) - z_cent;
}

inline bool check_crop(const float x, const float y, const float cy, const float sy,
                        const float* map, const int map_size_px, const float res,
                        const float car_l2, const float car_w2)
{
    float res_inv = 1.0f / res;
    int img_X, img_Y, patch_length_px = int(2*car_l2*res_inv), patch_width_px = int(2*car_w2*res_inv);
    float px, py, offset_x, offset_y;
    bool valid = true;
    for(int i=0; i < patch_length_px; i++)
    {
        offset_x = (i*res) - (car_l2);
        for(int j=0; j < patch_width_px; j++)
        {
            offset_y = (j*res) - (car_w2);
            px = offset_x*cy - offset_y*sy + x;
            py = offset_x*sy + offset_y*cy + y;
            valid = px > 0 && px < map_size_px*res && py > 0 && py < map_size_px*res && map_to_elev(px, py, map, map_size_px, res_inv) > 250.0;
            if(!valid)
            {
                return false;
            }
        }
    }
    return true;
}

inline float wrap_to_pi(float x) {
    return std::fmod(x + M_PI, 2 * M_PI) - M_PI;
}

inline void kinematic_launcher(float *state, const float *controls, const float *BEVmap_height, const float *BEVmap_cost, bool *valid,
                        float *cost, float dt, int rollouts, int timesteps, int NX, int NC, float throttle_to_wheelspeed, float steering_max, int BEVmap_size_px, float BEVmap_res,
                        float car_l2, float car_w2) {
    float z;
    float st, th;
    float x, y, yaw, vx, wz;
    int t = 0, state_base, control_base;
    float w, K;
    float cy, sy;
    float res_inv = 1.0f / BEVmap_res;

    for (int k = 0; k < rollouts; k++)
    {

        state_base = k * NX;
        control_base = k * NC;
        // asume constant controls for all timesteps
        st = controls[control_base + st_index] * steering_max;
        w = controls[control_base + th_index] * throttle_to_wheelspeed;
        K = tan(st) / (car_l2 * 2);

        x = state[state_base + x_index];
        y = state[state_base + y_index];
        yaw = state[state_base + yaw_index];

        vx = w;
        wz = K * w;
        for (t = 0; t < timesteps; ++t) {
            yaw = wrap_to_pi(yaw + wz * dt);
            cy = cos(yaw);
            sy = sin(yaw);

            x += dt * vx * cy;
            y += dt * vx * sy;
            if(valid[k] && !check_crop(x, y, cy, sy, BEVmap_cost, BEVmap_size_px, BEVmap_res, car_l2, car_w2))
            {
                valid[k] = false;
                break;
            }
        }
        cost[k] = abs(vx) * timesteps * dt;
        state[state_base + x_index] = x;
        state[state_base + y_index] = y;
        state[state_base + yaw_index] = yaw;
    }
}

inline void kinodynamic_launcher(float *state, const float *controls, const float *BEVmap_height, const float *BEVmap_cost, bool *valid,
                        float *cost, float dt, int rollouts, int timesteps, int NX, int NC, float throttle_to_accel, float steering_max, int BEVmap_size_px, float BEVmap_res,
                        float car_l2, float car_w2, float max_vel, float min_vel, float RI, float max_vert_acc, float max_theta) {
    float res_inv = 1.0f / BEVmap_res;

    float fl[3], fr[3], bl[3], br[3];
    float z;
    float st, th;
    float vx, vy, vz, ax, ay, az, wx, wy, wz;
    float cp, sp, cr, sr, ct, cy, sy;
    float x, y, roll, pitch, yaw;
    int t = 0, state_base, control_base;
    float w, K;
    float last_pitch, last_roll, last_vx;

    x = state[0 + x_index];
    y = state[0 + y_index];
    yaw = state[0 + yaw_index];
    vx = state[0 + vx_index];
    wz = state[0 + wz_index];

    cy = cosf(yaw);
    sy = sinf(yaw);
    get_footprint_z(fl, fr, bl, br, z, x, y, cy, sy, BEVmap_height, BEVmap_size_px, res_inv, car_l2, car_w2);
    float initial_roll = std::atan2((fl[2] + bl[2]) - (fr[2] + br[2]), 4 * car_w2);
    float initial_pitch = std::atan2((bl[2] + br[2]) - (fl[2] + fr[2]), 4 * car_l2);

    for (int k = 0; k < rollouts; ++k) {
        state_base = k * NX;
        control_base = k * NC;
        // asume constant controls for all timesteps
        st = controls[control_base + st_index] * steering_max;
        K = std::tan(st) / (car_l2 * 2);

        x = state[state_base + x_index];
        y = state[state_base + y_index];
        yaw = state[state_base + yaw_index];
        vx = state[state_base + vx_index];
        ax = controls[control_base + th_index] * throttle_to_accel;
        vy = 0;
        vz = 0;
        wz = K * vx;
        last_roll = initial_roll;
        last_pitch = initial_pitch;
        last_vx = vx;
        valid[k] = true;

        for (t = 0; t < timesteps; ++t) {
            cy = cosf(yaw);
            sy = sinf(yaw);

            get_footprint_z(fl, fr, bl, br, z, x, y, cy, sy, BEVmap_height, BEVmap_size_px, res_inv, car_l2, car_w2);
            roll = std::atan2((fl[2] + bl[2]) - (fr[2] + br[2]), 4 * car_w2);
            pitch = std::atan2((bl[2] + br[2]) - (fl[2] + fr[2]), 4 * car_l2);

            wx = (roll - last_roll) / dt;
            wy = (pitch - last_pitch) / dt;
            last_pitch = pitch;
            last_roll = roll;

            cp = cosf(pitch);
            sp = sinf(pitch);
            cr = cosf(roll);
            sr = sinf(roll);
            ct = nan_to_num(std::sqrt(1 - (sp * sp) - (sr * sr)), 0.0);

            vx += (ax + sp * GRAVITY) * dt;
            valid[k] = valid[k] && vx >= min_vel && vx <= max_vel; // a constraint, not a clamp (time reversible)
            ay = (vx * wz - sr * GRAVITY);
            az = GRAVITY * ct - vx * wy;
            wz = K * vx;

            yaw = wrap_to_pi(yaw + wz * dt);
            cy = cosf(yaw);
            sy = sinf(yaw);

            x += dt * (vx * (cp * cy) + vy * (sr * sp * cy - cr * sy) + vz * (cr * sp * cy + sr * sy));
            y += dt * (vx * (cp * sy) + vy * (sr * sp * sy + cr * cy) + vz * (cr * sp * sy - sr * cy));
            valid[k] = valid[k] && check_crop(x, y, cy, sy, BEVmap_cost, BEVmap_size_px, BEVmap_res, car_l2, car_w2);
            valid[k] = valid[k] && abs(vx * wy) < max_vert_acc;
            valid[k] = valid[k] && abs(ay/az) < RI;
            valid[k] = valid[k] && abs(pitch) < max_theta && abs(roll) < max_theta;
            if(!valid[k])
            {
                break;
            }
        }
        cost[k] = timesteps * dt;
        state[state_base + x_index] = x;
        state[state_base + y_index] = y;
        state[state_base + yaw_index] = yaw;
        state[state_base + vx_index] = vx;
        state[state_base + wz_index] = 0.0f;
    }
}

inline void hovercraft_launcher(float *state, const float *controls,
                        const float *BEVmap_height, const float *BEVmap_cost,
                        bool *valid, float *cost,
                        float dt, int rollouts, int timesteps, int NX, int NC,
                        float accel_max, float alpha_max, int BEVmap_size_px, float BEVmap_res,
                        float car_l2, float car_w2, float max_vel, float min_vel,
                        float max_omega, float RI, float max_vert_acc, float max_theta) {
    float res_inv = 1.0f / BEVmap_res;

    // Footprint corners for terrain sampling
    float fl[3], fr[3], bl[3], br[3];
    float z;

    // State variables
    float x, y, yaw;
    float vx_body, vy_body, omega;  // body frame velocities
    float ax_body, ay_body, alpha;  // control inputs (body frame accelerations)
    float cy, sy;
    float vx_world, vy_world;  // world frame velocities for position update

    // Terrain-induced variables
    float roll, pitch;
    float last_roll, last_pitch;
    float wx, wy;  // roll and pitch rates
    float cp, sp, cr, sr, ct;
    float ay_gravity, az;

    int t, state_base, control_base;

    // Get initial terrain state for all rollouts (they start from same position)
    x = state[0 + hc_x_index];
    y = state[0 + hc_y_index];
    yaw = state[0 + hc_yaw_index];
    cy = cosf(yaw);
    sy = sinf(yaw);
    get_footprint_z(fl, fr, bl, br, z, x, y, cy, sy, BEVmap_height, BEVmap_size_px, res_inv, car_l2, car_w2);
    float initial_roll = std::atan2((fl[2] + bl[2]) - (fr[2] + br[2]), 4 * car_w2);
    float initial_pitch = std::atan2((bl[2] + br[2]) - (fl[2] + fr[2]), 4 * car_l2);

    for (int k = 0; k < rollouts; ++k) {
        state_base = k * NX;
        control_base = k * NC;

        // Get initial state
        x = state[state_base + hc_x_index];
        y = state[state_base + hc_y_index];
        yaw = state[state_base + hc_yaw_index];
        vx_body = state[state_base + hc_vx_index];
        vy_body = state[state_base + hc_vy_index];
        omega = state[state_base + hc_omega_index];

        // Get control inputs (normalized controls scaled by max values)
        ax_body = controls[control_base + hc_ax_index] * accel_max;
        ay_body = controls[control_base + hc_ay_index] * accel_max;
        alpha = controls[control_base + hc_alpha_index] * alpha_max;

        last_roll = initial_roll;
        last_pitch = initial_pitch;
        valid[k] = true;

        for (t = 0; t < timesteps; ++t) {
            cy = cosf(yaw);
            sy = sinf(yaw);

            // Get terrain elevation at footprint corners
            get_footprint_z(fl, fr, bl, br, z, x, y, cy, sy, BEVmap_height, BEVmap_size_px, res_inv, car_l2, car_w2);
            roll = std::atan2((fl[2] + bl[2]) - (fr[2] + br[2]), 4 * car_w2);
            pitch = std::atan2((bl[2] + br[2]) - (fl[2] + fr[2]), 4 * car_l2);

            // Calculate roll and pitch rates
            wx = (roll - last_roll) / dt;
            wy = (pitch - last_pitch) / dt;
            last_pitch = pitch;
            last_roll = roll;

            // Trig functions for gravity projection
            cp = cosf(pitch);
            sp = sinf(pitch);
            cr = cosf(roll);
            sr = sinf(roll);
            ct = nan_to_num(std::sqrt(1 - (sp * sp) - (sr * sr)), 0.0);

            // Update body frame velocities with control accelerations and gravity effects
            // Gravity contributes to forward velocity through pitch
            vx_body += (ax_body + sp * GRAVITY) * dt;
            // Gravity contributes to lateral velocity through roll
            vy_body += (ay_body - sr * GRAVITY) * dt;
            omega += alpha * dt;

            // Velocity limits (same for x and y body frame): constraints, not clamps (time reversible)
            valid[k] = valid[k] && vx_body >= min_vel && vx_body <= max_vel && vy_body >= min_vel &&
                       vy_body <= max_vel && omega >= -max_omega && omega <= max_omega;

            // Update yaw angle
            yaw = wrap_to_pi(yaw + omega * dt);
            cy = cosf(yaw);
            sy = sinf(yaw);

            // Transform body velocities to world frame and update position
            // Using full rotation matrix with roll/pitch effects
            vx_world = vx_body * (cp * cy) + vy_body * (sr * sp * cy - cr * sy);
            vy_world = vx_body * (cp * sy) + vy_body * (sr * sp * sy + cr * cy);
            x += vx_world * dt;
            y += vy_world * dt;

            // Calculate lateral and vertical accelerations for stability checks
            ay_gravity = (vx_body * omega - sr * GRAVITY);  // lateral acceleration from turning + gravity
            az = GRAVITY * ct - vx_body * wy - vy_body * wx;  // vertical acceleration

            // Validity checks
            valid[k] = valid[k] && check_crop(x, y, cy, sy, BEVmap_cost, BEVmap_size_px, BEVmap_res, car_l2, car_w2);
            // Vertical acceleration check for both vx and vy (no non-holonomic constraint)
            valid[k] = valid[k] && std::abs(vx_body * wy) < max_vert_acc;
            valid[k] = valid[k] && std::abs(vy_body * wx) < max_vert_acc;
            // Rollover index check
            valid[k] = valid[k] && std::abs(ay_gravity / az) < RI;
            // Max pitch/roll angle check
            valid[k] = valid[k] && std::abs(pitch) < max_theta && std::abs(roll) < max_theta;

            if(!valid[k]) {
                break;
            }
        }

        // Cost is time elapsed
        cost[k] = timesteps * dt;

        // Store final state
        state[state_base + hc_x_index] = x;
        state[state_base + hc_y_index] = y;
        state[state_base + hc_yaw_index] = yaw;
        state[state_base + hc_vx_index] = vx_body;
        state[state_base + hc_vy_index] = vy_body;
        state[state_base + hc_omega_index] = omega;
    }
}
// ---- end of copy ----

// Model constants that the original node classes read instead of node_info.
constexpr float kNodesDelTheta = 90.0f; // degrees, used by calc_index/get_index
constexpr float kNodesMaxVel = 10.0f;   // kinodynamic_node.heuristic divides by this
constexpr float kKinematicHashRes = 0.0625f; // kinematic_node.hash cell size

} // namespace paper

class Environment {
  float *h_heightmap = nullptr, *h_costmap = nullptr;
  int map_size_px = 0;
  std::vector<float> controls; // K x n_cont, the pickled node_info["controls"]
  int n_succ;
  float dt, map_res, car_l2, car_w2, step_size, epsilon;
  double rs_rho; // Reeds-Shepp turning radius, 1 / node_info["max_curvature"]
  float max_vel = 0, min_vel = 0, RI = 0, max_vert = 0, max_theta = 0;
  float max_omega = 0, accel_max = 0, alpha_max = 0;
  int omp_threads; // OpenMP threads per successor call (one per control at most)
  cpu_set_t process_cpus; // CPUs of the constructing thread: the taskset block

public:
  int timesteps;
  int time_direction;
  float resolution[n_dims];
  float tolerance[n_dims];
  float local_controllability_radius[n_dims];
  NearMeet2PBVP near_meet_;
#define IGHASTAR_MEET_ANGULAR_DIMS(env) ((env)->near_meet_.angular_dims)
  sampling::GoalSamplingConfig goal_sampling;
  float division_factor;

  // One-way search only (run_one.py sets it for IGHA*): see reached_goal_region.
  bool goal_cost_includes_near_meet = false;
  std::unordered_set<const Node *> goal_cost_added; // vertices whose g already includes it

  // Adaptive IGHA* (ighastar Environments/README.md): experiment_info_default h_ada {type, weight} turns on
  // f_ada = g + h_ada in Succ. weighted: weight * h. grid: weight * the cost-to-go over a grid of free cells (no
  // car dynamics), in h's units: 8-connected Dijkstra from the goal over 2 x 2 pixel cells, a cell free when all
  // its pixels pass check_crop's costmap test (> 250) and it is more than half the car's width from any other
  // cell (or the map edge). Built once per goal and world. Neither is admissible in general.
  bool ada_on = false, ada_grid_type = false;
  float ada_weight = 1.f;
  std::vector<float> ada_grid; // metres to the goal, per cell; kAdaUnreached where unreached
  int ada_n = 0;
  float ada_cell = 0.f, ada_goal[2] = {NAN, NAN};
  static constexpr int kAdaCellPx = 2;
  static constexpr float kAdaUnreached = 1e6f;

  bool has_adaptive_heuristic() const { return ada_on; }

  float h_speed() const { // heuristic() is distance / h_speed()
#if PAPER_MODEL == PAPER_KINEMATIC
    return 1.f;
#elif PAPER_MODEL == PAPER_KINODYNAMIC
    return paper::kNodesMaxVel;
#else
    return 1.5f * max_vel;
#endif
  }

  void build_ada_grid(const float *goal) {
    const int n = map_size_px / kAdaCellPx;
    ada_n = n;
    ada_cell = map_res * kAdaCellPx;
    std::vector<float> clear(n * n); // distance to the nearest blocked cell, in cells (chamfer 1, sqrt 2)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        bool free = true;
        for (int b = 0; b < kAdaCellPx && free; ++b)
          for (int a = 0; a < kAdaCellPx && free; ++a)
            free = h_costmap[(j * kAdaCellPx + b) * map_size_px + i * kAdaCellPx + a] > 250.0f;
        clear[j * n + i] = free ? FLT_MAX : 0.f;
      }
    const float d1 = 1.f, d2 = std::sqrt(2.f);
    auto at = [&](int i, int j) { return (i < 0 || j < 0 || i >= n || j >= n) ? 0.f : clear[j * n + i]; };
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        float &c = clear[j * n + i];
        c = std::min({c, at(i - 1, j) + d1, at(i, j - 1) + d1, at(i - 1, j - 1) + d2, at(i + 1, j - 1) + d2});
      }
    for (int j = n - 1; j >= 0; --j)
      for (int i = n - 1; i >= 0; --i) {
        float &c = clear[j * n + i];
        c = std::min({c, at(i + 1, j) + d1, at(i, j + 1) + d1, at(i + 1, j + 1) + d2, at(i - 1, j + 1) + d2});
      }
    const float need = car_w2 / ada_cell;
    ada_grid.assign(n * n, kAdaUnreached);
    const int gi = std::clamp(int(goal[0] / ada_cell), 0, n - 1), gj = std::clamp(int(goal[1] / ada_cell), 0, n - 1);
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
    ada_grid[gj * n + gi] = 0.f;
    open.push({0.f, gj * n + gi});
    while (!open.empty()) {
      auto [d, c] = open.top();
      open.pop();
      if (d > ada_grid[c])
        continue;
      const int i = c % n, j = c / n;
      for (int dj = -1; dj <= 1; ++dj)
        for (int di = -1; di <= 1; ++di) {
          const int a = i + di, b = j + dj;
          if ((di == 0 && dj == 0) || a < 0 || b < 0 || a >= n || b >= n || clear[b * n + a] <= need)
            continue;
          const float nd = d + ada_cell * ((di != 0 && dj != 0) ? d2 : d1);
          if (nd < ada_grid[b * n + a]) {
            ada_grid[b * n + a] = nd;
            open.push({nd, b * n + a});
          }
        }
    }
    ada_goal[0] = goal[0];
    ada_goal[1] = goal[1];
  }

  float h_adaptive(float *pose, float *goal) {
    if (!ada_grid_type)
      return ada_weight * heuristic(pose, goal);
    if (goal[0] != ada_goal[0] || goal[1] != ada_goal[1])
      build_ada_grid(goal);
    const int i = int(pose[0] / ada_cell), j = int(pose[1] / ada_cell);
    if (i < 0 || j < 0 || i >= ada_n || j >= ada_n)
      return ada_weight * kAdaUnreached;
    return ada_weight * ada_grid[j * ada_n + i] / h_speed();
  }

  Environment(const py::dict &config, int time_direction_ = 1)
      : time_direction(time_direction_) {
    auto info = config["experiment_info_default"].cast<py::dict>();
    auto node_info = info["node_info"].cast<py::dict>();
    division_factor = info["division_factor"].cast<float>();
    epsilon = info["epsilon"].cast<float>();
    float res = info["resolution"].cast<float>();
    // Bi-IGHA*'s near-meet anchor resolution. Absent for one-way search.
    float lcr = info.contains("LCR") ? info["LCR"].cast<float>() : res;
    omp_threads = info.contains("omp_threads") ? info["omp_threads"].cast<int>() : 1;
    if (info.contains("h_ada")) {
      auto h_ada = info["h_ada"].cast<py::dict>();
      const std::string type = h_ada["type"].cast<std::string>();
      TORCH_CHECK(type == "weighted" || type == "grid", "h_ada type must be weighted or grid, got ", type);
      ada_on = true;
      ada_grid_type = type == "grid";
      ada_weight = h_ada.contains("weight") ? h_ada["weight"].cast<float>() : 1.f;
      TORCH_CHECK(ada_weight > 0.f && std::isfinite(ada_weight), "h_ada weight must be positive and finite");
    }
    goal_cost_includes_near_meet = info.contains("goal_cost_includes_near_meet") &&
                                   info["goal_cost_includes_near_meet"].cast<bool>();
    TORCH_CHECK(sched_getaffinity(0, sizeof(process_cpus), &process_cpus) == 0,
                "sched_getaffinity failed");

    map_res = node_info["map_res"].cast<float>();
    car_l2 = node_info["length"].cast<float>() / 2;
    car_w2 = node_info["width"].cast<float>() / 2;
    timesteps = node_info["timesteps"].cast<int>();
    dt = node_info["dt"].cast<float>() * float(time_direction);
    step_size = node_info["step_size"].cast<float>();
    auto rows = node_info["controls"].cast<std::vector<std::vector<float>>>();
    n_succ = static_cast<int>(rows.size());
    for (const auto &row : rows) {
      TORCH_CHECK(static_cast<int>(row.size()) == n_cont,
                  "node_info controls rows must have n_cont entries");
      controls.insert(controls.end(), row.begin(), row.end());
    }

    const float d_th = paper::kNodesDelTheta / 57.3f;
#if PAPER_MODEL == PAPER_KINEMATIC
    rs_rho = 1.0 / node_info["max_curvature"].cast<double>();
    const float scale[n_dims] = {1, 1, d_th};
    const float tol[n_dims] = {paper::kKinematicHashRes, paper::kKinematicHashRes,
                               paper::kKinematicHashRes * d_th};
#elif PAPER_MODEL == PAPER_KINODYNAMIC
    rs_rho = 1.0 / node_info["max_curvature"].cast<double>();
    float del_vel = node_info["del_vel"].cast<float>();
    max_vel = node_info["max_vel"].cast<float>();
    min_vel = node_info["min_vel"].cast<float>();
    RI = node_info["RI"].cast<float>();
    max_vert = node_info["max_vert"].cast<float>();
    max_theta = node_info["max_theta"].cast<float>(); // radians in the pickle
    const float scale[n_dims] = {1, 1, d_th, del_vel, 1}; // wz is not hashed
    const float tol[n_dims] = {0, 0, 0, 0, 0};            // exact hash(pose)
#else
    float del_vel = node_info["del_vel"].cast<float>();
    max_vel = node_info["max_vel"].cast<float>();
    min_vel = node_info["min_vel"].cast<float>();
    max_omega = node_info["max_omega"].cast<float>();
    accel_max = node_info["accel_max"].cast<float>();
    alpha_max = node_info["alpha_max"].cast<float>();
    RI = node_info["RI"].cast<float>();
    max_vert = node_info["max_vert"].cast<float>();
    max_theta = node_info["max_theta"].cast<float>() / 57.3f; // degrees here
    const float scale[n_dims] = {1, 1, d_th, del_vel, del_vel, d_th};
    const float tol[n_dims] = {0, 0, 0, 0, 0, 0};
#endif
    for (int i = 0; i < n_dims; ++i) {
      resolution[i] = res * scale[i];
      local_controllability_radius[i] = lcr * scale[i];
      tolerance[i] = tol[i];
    }
    goal_sampling = sampling::load_goal_sampling(config, n_dims,
                                                 local_controllability_radius);
    near_meet_.load(config, n_dims, local_controllability_radius,
                    goal_sampling.angular_dims, n_cont);
  }

  virtual ~Environment() {
    delete[] h_costmap;
    delete[] h_heightmap;
  }

  // Channel 0 is the costmap and channel 1 the elevation, as utils.get_map.
  void set_world(torch::Tensor world) {
    // Every search starts here. Popped vertices stay alive (Seen) for a whole search, so within one search
    // no address in goal_cost_added is reused; across searches it could be.
    goal_cost_added.clear();
    ada_goal[0] = ada_goal[1] = NAN; // a new world needs a new grid
    TORCH_CHECK(world.dim() == 3 && world.size(2) == 2,
                "World tensor must be H x W x 2 (costmap, heightmap)");
    TORCH_CHECK(world.dtype() == torch::kFloat32, "World tensor must be float32");
    TORCH_CHECK(world.device().is_cpu(), "World tensor must be on CPU");
    TORCH_CHECK(world.size(0) == world.size(1), "World must be square");
    const int n = world.size(0) * world.size(1);
    auto cost = world.index({torch::indexing::Slice(), torch::indexing::Slice(), 0}).contiguous();
    auto elev = world.index({torch::indexing::Slice(), torch::indexing::Slice(), 1}).contiguous();
    delete[] h_costmap;
    delete[] h_heightmap;
    h_costmap = new float[n];
    h_heightmap = new float[n];
    std::memcpy(h_costmap, cost.data_ptr<float>(), n * sizeof(float));
    std::memcpy(h_heightmap, elev.data_ptr<float>(), n * sizeof(float));
    map_size_px = world.size(0);
  }

  std::shared_ptr<Node> create_Node(float *pose) {
    return std::make_shared<Node>(pose, nullptr, nullptr, 0, resolution,
                                  tolerance, division_factor, timesteps,
                                  local_controllability_radius, time_direction);
  }

  float distance(float *pose, float *goal) {
    float dx = pose[0] - goal[0];
    float dy = pose[1] - goal[1];
    return std::sqrt(dx * dx + dy * dy);
  }

  float heuristic(float *pose, float *goal) {
#if PAPER_MODEL == PAPER_KINEMATIC
    return distance(pose, goal);
#elif PAPER_MODEL == PAPER_KINODYNAMIC
    return distance(pose, goal) / paper::kNodesMaxVel;
#else
    return distance(pose, goal) / (1.5f * max_vel);
#endif
  }

  // near_meet_distance.
  float compute_near_meet_distance(float *pose1, float *pose2) {
#if PAPER_MODEL == PAPER_KINEMATIC
    return distance(pose1, pose2);
#elif PAPER_MODEL == PAPER_KINODYNAMIC
    return distance(pose1, pose2) / max_vel;
#else
    return distance(pose1, pose2) / (1.5f * max_vel);
#endif
  }

  // The search's goal test. With goal_cost_includes_near_meet (one-way search), a vertex that passes it
  // has the near-meet distance to the goal added to its g, once: the original IGHA* records a goal at
  // u.cost + u.near_meet_distance(goal), and the C++ search records the g of the popped vertex right after
  // this test. The vertex is not expanded after it, and the G and V tables keep the g it was inserted with,
  // as Python's do. (Adding it when the vertex is created instead let it lose its cell to cheaper vertices.)
  bool reached_goal_region(std::shared_ptr<Node> v, std::shared_ptr<Node> goal) {
    const bool reached = in_goal_region(v, goal);
    if (reached && goal_cost_includes_near_meet && time_direction == 1 && goal_cost_added.insert(v.get()).second)
      v->g.value += compute_near_meet_distance(v->pose, goal->pose);
    return reached;
  }

  bool in_goal_region(const std::shared_ptr<Node> &v, const std::shared_ptr<Node> &goal) {
#if PAPER_MODEL == PAPER_HOVERCRAFT
    return distance(v->pose, goal->pose) < epsilon &&
           std::fabs(v->pose[3] - goal->pose[3]) < 2 &&
           std::fabs(v->pose[4] - goal->pose[4]) < 2 &&
           std::fabs(v->pose[5] - goal->pose[5]) < 0.5;
#else
    double q0[3] = {v->pose[0], v->pose[1], v->pose[2]};
    double q1[3] = {goal->pose[0], goal->pose[1], goal->pose[2]};
    bool close = ReedsSheppStateSpace(rs_rho).distance(q0, q1) < epsilon;
#if PAPER_MODEL == PAPER_KINODYNAMIC
    close = close && std::fabs(v->pose[3] - goal->pose[3]) < 2.0;
#endif
    return close;
#endif
  }

  bool valid_pose(const float *pose) const {
    return paper::check_crop(pose[0], pose[1], std::cos(pose[2]), std::sin(pose[2]),
                             h_costmap, map_size_px, map_res, car_l2, car_w2);
  }

  void check_validity(float *start, float *goal, bool *result) {
    result[0] = valid_pose(start);
    result[1] = valid_pose(goal);
  }

  void check_validity_batched(const std::vector<float *> &states,
                              std::vector<bool> &results) {
    results.resize(states.size());
    for (size_t i = 0; i < states.size(); ++i) {
      results[i] = valid_pose(states[i]);
    }
  }

  IGHASTAR_FILTER_TRAJECTORIES_ALL

  void solve_2pBVP(
      const std::vector<std::pair<std::shared_ptr<Node>, std::shared_ptr<Node>>> &pairs,
      std::vector<bool> &valid, std::vector<std::vector<float>> &trajectories) {
    solve_near_meet(this, pairs, valid, trajectories);
  }

  virtual std::vector<std::shared_ptr<Node>>
  sample_goals(std::shared_ptr<Node> start, std::shared_ptr<Node> goal) {
    return sampling::default_sample_goals(this, std::move(start), std::move(goal));
  }

  // Final states, validity and edge cost of every control from pose, as the
  // rollout call in the matching original Succ.
  void rollout(const float *pose, std::vector<float> &state,
               std::unique_ptr<bool[]> &valid, std::vector<float> &cost) {
    state.resize(n_succ * n_dims);
    cost.assign(n_succ, 0.f);
    valid.reset(new bool[n_succ]);
    std::fill(valid.get(), valid.get() + n_succ, true);
    // BiIGHAStar::search pins its two threads to CPUs 0 and 1, and an OpenMP
    // team inherits its creator's CPUs. Put each calling thread back on the
    // process's CPUs once, before its first parallel region.
    static thread_local bool unpinned = false;
    if (!unpinned) {
      TORCH_CHECK(sched_setaffinity(0, sizeof(process_cpus), &process_cpus) == 0,
                  "sched_setaffinity failed");
      unpinned = true;
    }
    // One launcher call per control. Each rollout starts from the same pose and
    // touches only its own slot, so this equals one call with n_succ rollouts.
#pragma omp parallel for num_threads(omp_threads) schedule(static, 1) if (omp_threads > 1)
    for (int k = 0; k < n_succ; ++k) {
      float *s = &state[k * n_dims];
      std::memcpy(s, pose, n_dims * sizeof(float));
      const float *c = &controls[k * n_cont];
#if PAPER_MODEL == PAPER_KINEMATIC
      paper::kinematic_launcher(s, c, h_heightmap, h_costmap, &valid[k], &cost[k],
                                dt, 1, timesteps, n_dims, n_cont, step_size, 1.0f,
                                map_size_px, map_res, car_l2, car_w2);
#elif PAPER_MODEL == PAPER_KINODYNAMIC
      paper::kinodynamic_launcher(s, c, h_heightmap, h_costmap, &valid[k], &cost[k],
                                  dt, 1, timesteps, n_dims, n_cont, step_size, 1.0f,
                                  map_size_px, map_res, car_l2, car_w2, max_vel,
                                  min_vel, RI, max_vert, max_theta);
#else
      paper::hovercraft_launcher(s, c, h_heightmap, h_costmap, &valid[k], &cost[k],
                                 dt, 1, timesteps, n_dims, n_cont, accel_max,
                                 alpha_max, map_size_px, map_res, car_l2, car_w2,
                                 max_vel, min_vel, max_omega, RI, max_vert,
                                 max_theta);
#endif
    }
  }

  std::vector<std::shared_ptr<Node>> Succ(std::shared_ptr<Node> node,
                                          std::shared_ptr<Node> goal) {
    TORCH_CHECK(h_costmap != nullptr, "set_world was not called");
    std::vector<float> state, cost;
    std::unique_ptr<bool[]> valid;
    rollout(node->pose, state, valid, cost);
    std::vector<std::shared_ptr<Node>> neighbors;
    for (int k = 0; k < n_succ; ++k) {
      if (!valid[k]) {
        continue;
      }
      float *pose = &state[k * n_dims];
#if PAPER_MODEL == PAPER_KINEMATIC
      // kinematic_node.Succ drops a child within 0.5 m of the parent of the
      // expanded vertex, once that vertex has a grandparent.
      if (node->parent && node->parent->parent &&
          distance(pose, node->parent->pose) < 0.5f) {
        continue;
      }
#endif
      auto child = std::make_shared<Node>(
          pose, nullptr, node, node->g + time_direction * cost[k], resolution,
          tolerance, division_factor, timesteps, local_controllability_radius,
          time_direction);
      child->f = child->g + heuristic(child->pose, goal->pose);
      child->f_ada = ada_on ? child->g + h_adaptive(child->pose, goal->pose) : child->f;
      neighbors.push_back(child);
    }
    return neighbors;
  }

  void ensure_batch_capacity(int /*max_batch*/) {}

  std::vector<std::vector<std::shared_ptr<Node>>>
  Succ_batched(const std::vector<std::shared_ptr<Node>> &nodes,
               std::shared_ptr<Node> goal) {
    std::vector<std::vector<std::shared_ptr<Node>>> results;
    results.reserve(nodes.size());
    for (const auto &node : nodes) {
      results.push_back(Succ(node, goal));
    }
    return results;
  }

  // One row per vertex, like the Python path_list. No substeps are stored.
  torch::Tensor convert_node_list_to_path_tensor(std::vector<std::shared_ptr<Node>> node_list) {
    return path_tensor_from_nodes(node_list);
  }

  torch::Tensor convert_node_list_to_controls_tensor(std::vector<std::shared_ptr<Node>> node_list) {
    return controls_tensor_from_nodes(node_list);
  }
};
