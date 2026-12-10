// SST (OMPL, C++) on the benchmark car models: propagate / check_validity / goal, ArcCostObjective (kinematic) and
// DurationCostObjective (kinodynamic), both without a cost-to-go heuristic. The dynamics are paper_env.h's
// rollouts, so SST, IGHA* and Bi-IGHA* share one model. The solve loop (chunks, expansion counting, cost backfill) stays in Python: see
// sst_run.py. Build with build.sst_module(model): PAPER_MODEL 0 (kinematic), 1 (kinodynamic) or 2 (hovercraft).
#include "paper_env.h"

#include <ompl/base/Goal.h>
#include <ompl/base/OptimizationObjective.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/control/SimpleSetup.h>
#include <ompl/control/planners/sst/SST.h>
#include <ompl/control/spaces/RealVectorControlSpace.h>
#include <ompl/util/Console.h>
#include <ompl/util/RandomNumbers.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace ob = ompl::base;
namespace oc = ompl::control;
namespace py = pybind11;

#if PAPER_MODEL == PAPER_KINEMATIC
constexpr int kDims = 3; // x, y, yaw * theta_scaler
#elif PAPER_MODEL == PAPER_KINODYNAMIC
constexpr int kDims = 4; // x, y, yaw * theta_scaler, v * velocity_scaler
#else
constexpr int kDims = 6; // x, y, yaw * theta_scaler, vx, vy * velocity_scaler, omega * omega_scaler
#endif
constexpr int kCont = PAPER_MODEL == PAPER_HOVERCRAFT ? 3 : 2;
constexpr double kThetaScaler = 2.0 / M_PI;   // original SST theta_scaler
constexpr double kVelocityScaler = 2.0 / 5.0; // original SST velocity_scaler
constexpr double kOmegaScaler = 2.0 / M_PI;    // original SST omega_scaler (hovercraft)

// The scale of state coordinate j in the OMPL state space.
constexpr double scale(int j) {
  return j == 2 ? kThetaScaler : (j == 3 || j == 4) ? kVelocityScaler : j == 5 ? kOmegaScaler : 1.0;
}

struct Model {
  const float *cost = nullptr, *height = nullptr;
  int map_px = 0;
  float map_res, car_l2, car_w2, dt, step_size, max_vel, min_vel, RI, max_vert, max_theta;
  float accel_max, alpha_max, max_omega; // hovercraft
  int timesteps;
  double rs_rho;  // 1 / the original max_curvature
  long long calls = 0;  // dynamics calls (original SST _install_counted_propagator)

  // the original check_validity: the footprint at yaw = state[2], the scaled value, as Python passes it.
  bool valid(const double *s) const {
    const float yaw = static_cast<float>(s[2]);
    return paper::check_crop(static_cast<float>(s[0]), static_cast<float>(s[1]), std::cos(yaw), std::sin(yaw),
                             cost, map_px, map_res, car_l2, car_w2);
  }

  // the original propagate: one rollout of `timesteps` steps; an invalid one leaves the state where it was.
  void propagate(const double *s, const double *u, double *out) {
    ++calls;
    float state[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < kDims; ++j)
      state[j] = static_cast<float>(s[j] / scale(j));
    float control[3] = {0.f, 0.f, 0.f};
    for (int j = 0; j < kCont; ++j)
      control[j] = static_cast<float>(u[j]);
    bool ok = true;
    float c = 0.f;
#if PAPER_MODEL == PAPER_KINEMATIC
    paper::kinematic_launcher(state, control, height, cost, &ok, &c, dt, 1, timesteps, 3, 2, step_size, 1.0f, map_px,
                              map_res, car_l2, car_w2);
#elif PAPER_MODEL == PAPER_KINODYNAMIC
    paper::kinodynamic_launcher(state, control, height, cost, &ok, &c, dt, 1, timesteps, 5, 2, step_size, 1.0f,
                                map_px, map_res, car_l2, car_w2, max_vel, min_vel, RI, max_vert, max_theta);
#else
    paper::hovercraft_launcher(state, control, height, cost, &ok, &c, dt, 1, timesteps, 6, 3, accel_max, alpha_max,
                               map_px, map_res, car_l2, car_w2, max_vel, min_vel, max_omega, RI, max_vert, max_theta);
#endif
    if (!ok) {
      std::copy(s, s + kDims, out);
      return;
    }
    for (int j = 0; j < kDims; ++j)
      out[j] = static_cast<double>(state[j]) * scale(j);
  }

  // the original reeds_shepp_distance: on the unscaled (x, y, yaw).
  double rs_distance(const double *s, const double *g) const {
    double q0[3] = {s[0], s[1], s[2] / kThetaScaler}, q1[3] = {g[0], g[1], g[2] / kThetaScaler};
    return ReedsSheppStateSpace(rs_rho).distance(q0, q1);
  }
};

// kinematic_goal / kinodynamic_goal. Only the one-argument isSatisfied, like the Python classes (their second
// def replaces the first): OMPL's two-argument one then reports an infinite distance. A plain Goal, so SST's
// goal bias never samples it.
class Goal : public ob::Goal {
public:
  Goal(const ob::SpaceInformationPtr &si, std::vector<double> center, double eps, const Model *m)
      : ob::Goal(si), center_(std::move(center)), eps_(eps), m_(m) {}
  bool isSatisfied(const ob::State *st) const override {
    const double *s = st->as<ob::RealVectorStateSpace::StateType>()->values;
    const double *g = center_.data();
#if PAPER_MODEL == PAPER_HOVERCRAFT
    // hovercraft_node.reached_goal_region: xy distance, and velocities and omega close
    return std::hypot(s[0] - g[0], s[1] - g[1]) < eps_ &&
           std::fabs(s[3] / kVelocityScaler - g[3] / kVelocityScaler) < 2.0 &&
           std::fabs(s[4] / kVelocityScaler - g[4] / kVelocityScaler) < 2.0 &&
           std::fabs(s[5] / kThetaScaler - g[5] / kThetaScaler) < 0.5; // omega is unscaled by theta_scaler
#else
    bool ok = m_->rs_distance(s, g) < eps_;
#if PAPER_MODEL == PAPER_KINODYNAMIC
    ok = ok && std::fabs(s[3] / kVelocityScaler - g[3] / kVelocityScaler) < 2.0; // 2 m/s
#endif
    return ok;
#endif
  }

private:
  std::vector<double> center_;
  double eps_;
  const Model *m_;
};

// The objectives, with no cost-to-go heuristic. Kinematic: ArcCostObjective, a motion costs the
// Reeds-Shepp length between its states (unscaled yaw). Kinodynamic: DurationCostObjective, every edge costs
// edge_duration. (The reported cost is (states - 1) * edge_duration either way; see sst_run.py.)
class Objective : public ob::OptimizationObjective {
public:
  Objective(const ob::SpaceInformationPtr &si, double edge, const Model *m)
      : ob::OptimizationObjective(si), edge_(edge), m_(m) {}
  ob::Cost stateCost(const ob::State *) const override { return ob::Cost(0.0); }
  ob::Cost motionCost(const ob::State *s1, const ob::State *s2) const override {
#if PAPER_MODEL == PAPER_KINEMATIC
    return ob::Cost(m_->rs_distance(s1->as<ob::RealVectorStateSpace::StateType>()->values,
                                    s2->as<ob::RealVectorStateSpace::StateType>()->values));
#else
    (void)s1;
    (void)s2;
    return ob::Cost(edge_);
#endif
  }

private:
  double edge_;
  const Model *m_;
};

class SST {
public:
  // problem: an exported problem (start, goal, epsilon, search_res, node_info); world: H x W x 2 float32.
  SST(const py::dict &problem, torch::Tensor world, unsigned int seed) : world_(world.contiguous()) {
    ompl::msg::setLogLevel(ompl::msg::LOG_NONE);
    ompl::RNG::setSeed(seed);
    auto ni = problem["node_info"].cast<py::dict>();
    m_.map_px = static_cast<int>(world_.size(0));
    cost_ = world_.select(2, 0).contiguous();
    height_ = world_.select(2, 1).contiguous();
    m_.cost = cost_.data_ptr<float>();
    m_.height = height_.data_ptr<float>();
    m_.map_res = ni["map_res"].cast<float>();
    m_.car_l2 = ni["length"].cast<float>() / 2;
    m_.car_w2 = ni["width"].cast<float>() / 2;
    m_.dt = ni["dt"].cast<float>();
    m_.timesteps = ni["timesteps"].cast<int>();
    m_.step_size = ni["step_size"].cast<float>();
    m_.rs_rho = 1.0 / (std::tan(25.0 / 57.3) / ni["length"].cast<double>()); // the original max_curvature
    if (PAPER_MODEL != PAPER_KINEMATIC) {
      m_.max_vel = ni["max_vel"].cast<float>();
      m_.min_vel = ni["min_vel"].cast<float>();
      m_.RI = ni["RI"].cast<float>();
      m_.max_vert = ni["max_vert"].cast<float>();
      m_.max_theta = ni["max_theta"].cast<float>(); // radians in the kinodynamic pickles
    }
    if (PAPER_MODEL == PAPER_HOVERCRAFT) {
      m_.max_theta /= 57.3f; // degrees in the hovercraft pickles (hovercraft_node: max_theta / 57.3)
      m_.max_omega = ni["max_omega"].cast<float>();
      m_.accel_max = ni["accel_max"].cast<float>();
      m_.alpha_max = ni["alpha_max"].cast<float>();
    }
    auto controls = ni["controls"].cast<std::vector<std::vector<float>>>();
    K_ = static_cast<int>(controls.size());

    // the original SST: RealVectorStateSpace with scaled yaw (and velocity) and these bounds.
    auto space = std::make_shared<ob::RealVectorStateSpace>(kDims);
    ob::RealVectorBounds b(kDims);
    b.setLow(0, 0);
    b.setHigh(0, world_.size(0) * static_cast<double>(m_.map_res));
    b.setLow(1, 0);
    b.setHigh(1, world_.size(1) * static_cast<double>(m_.map_res));
    b.setLow(2, -2 * M_PI * kThetaScaler);
    b.setHigh(2, 2 * M_PI * kThetaScaler);
    if (PAPER_MODEL == PAPER_KINODYNAMIC) { // the original SST min/max_velocity
      b.setLow(3, -10.0 * kVelocityScaler);
      b.setHigh(3, 10.0 * kVelocityScaler);
    }
    if (PAPER_MODEL == PAPER_HOVERCRAFT) { // the original SST: velocity +-5, omega +-1
      for (int j = 3; j < 5; ++j) {
        b.setLow(j, -5.0 * kVelocityScaler);
        b.setHigh(j, 5.0 * kVelocityScaler);
      }
      b.setLow(5, -1.0 * kOmegaScaler);
      b.setHigh(5, 1.0 * kOmegaScaler);
    }
    space->setBounds(b);
    auto cspace = std::make_shared<oc::RealVectorControlSpace>(space, kCont);
    ob::RealVectorBounds cb(kCont);
    for (int j = 0; j < kCont; ++j) {
      float lo = controls[0][j], hi = controls[0][j];
      for (auto &c : controls) {
        lo = std::min(lo, c[j]);
        hi = std::max(hi, c[j]);
      }
      cb.setLow(j, lo);
      cb.setHigh(j, hi);
    }
    cspace->setBounds(cb);

    ss_ = std::make_shared<oc::SimpleSetup>(cspace);
    auto si = ss_->getSpaceInformation();
    si->setStateValidityChecker([this](const ob::State *st) {
      return m_.valid(st->as<ob::RealVectorStateSpace::StateType>()->values);
    });
    si->setStatePropagator([this](const ob::State *s, const oc::Control *u, double, ob::State *out) {
      m_.propagate(s->as<ob::RealVectorStateSpace::StateType>()->values,
                   u->as<oc::RealVectorControlSpace::ControlType>()->values,
                   out->as<ob::RealVectorStateSpace::StateType>()->values);
    });
    si->setPropagationStepSize(m_.dt);
    si->setMinMaxControlDuration(1, 1);
    // the original SST edge_duration: dt * timesteps, times step_size for the kinematic model
    edge_ = m_.dt * m_.timesteps * (kDims == 3 ? m_.step_size : 1.0f);

    auto start = problem["start"].cast<std::vector<double>>(), goal = problem["goal"].cast<std::vector<double>>();
    std::vector<double> s0(kDims), g0(kDims);
    for (int j = 0; j < kDims; ++j) {
      s0[j] = start[j] * scale(j);
      g0[j] = goal[j] * scale(j);
    }
    ob::ScopedState<ob::RealVectorStateSpace> st(space);
    for (int j = 0; j < kDims; ++j)
      st[j] = s0[j];
    ss_->setStartState(st);
    ss_->setGoal(std::make_shared<Goal>(si, g0, problem["epsilon"].cast<double>(), &m_));
    ss_->setOptimizationObjective(std::make_shared<Objective>(si, edge_, &m_));
    auto planner = std::make_shared<oc::SST>(si);
    const double radius = problem["search_res"].cast<double>() / 2; // original SST resolution
    planner->setSelectionRadius(radius);
    planner->setPruningRadius(radius);
    planner->setGoalBias(0.05);
    ss_->setPlanner(planner);
  }

  // One ss.solve(ptc) with an IterationCounter(iterations): it counts every evaluation and stops at the
  // iterations-th, so a chunk runs iterations - 1 planner loop bodies.
  // Returns (dynamics calls so far, exact solution, solution path state count).
  std::tuple<long long, bool, int> solve_chunk(int iterations) {
    int count = 0;
    ob::PlannerTerminationCondition ptc([&] {
      ++count;
      return count >= iterations;
    });
    const ob::PlannerStatus status = ss_->solve(ptc);
    const bool exact = status == ob::PlannerStatus::EXACT_SOLUTION;
    const int states = exact ? static_cast<int>(ss_->getSolutionPath().getStateCount()) : 0;
    return {m_.calls, exact, states};
  }

  int K() const { return K_; }
  double edge_duration() const { return edge_; }

private:
  torch::Tensor world_, cost_, height_;
  Model m_;
  int K_ = 0;
  double edge_ = 0;
  std::shared_ptr<oc::SimpleSetup> ss_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  py::class_<SST>(mod, "SST")
      .def(py::init<const py::dict &, torch::Tensor, unsigned int>(), py::arg("problem"), py::arg("world"),
           py::arg("seed"))
      .def("solve_chunk", &SST::solve_chunk)
      .def_property_readonly("K", &SST::K)
      .def_property_readonly("edge_duration", &SST::edge_duration);
}
