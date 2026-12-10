// SST (OMPL, C++) on IGHAStar's Chipmunk pusht_multi: the Push-T twin of sst.cpp. No Python reference exists, so
// this mirrors IGHA*'s model as closely as the planner allows:
// - propagation: pusht_multi_physics::step_from_snapshot, the step Environment::Succ uses, with the
//   environment's caps and walls (an empty world: no interior walls, the right wall closed unless open_right);
// - control: a pusher target offset in [-r, r]^2 px (r = the largest action radius), clipped to the workspace,
//   where IGHA*'s ring puts its targets at radius r; an edge rollout_valid rejects leaves the state unchanged,
//   as the car SST's invalid edges do;
// - goal: Environment::reached_goal_region (each T at its goal pose and at rest); cost: edge_cost per edge;
// - expansions: sst_run.py's loop, with K = n_succ (directions x radii + hold per agent).
// The OMPL state is the pusht_multi state with coordinate j scaled by resolution[0] / resolution[j], so one
// IGHA* level-0 cell weighs the same in every dimension. Distances (SST's nearest neighbours, selection and
// pruning) use only the first hash_dims coordinates (pusher xy, each T's x y yaw), the ones IGHA* hashes
// vertices on; velocities are carried but not compared. SST's radii are resolution[0], the cell size IGHA* uses.
// Build with build.pusht_sst_module(config): pusht_multi.h's own flags plus OMPL.
#include "pusht_multi.h"

#include <ompl/base/Goal.h>
#include <ompl/base/OptimizationObjective.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/control/SimpleSetup.h>
#include <ompl/control/planners/sst/SST.h>
#include <ompl/control/spaces/RealVectorControlSpace.h>
#include <ompl/util/Console.h>
#include <ompl/util/RandomNumbers.h>

namespace ob = ompl::base;
namespace oc = ompl::control;

// RealVectorStateSpace whose distance compares the hash_dims coordinates only, as IGHA*'s hashing does.
class HashDimsSpace : public ob::RealVectorStateSpace {
public:
  HashDimsSpace() : ob::RealVectorStateSpace(n_dims) {}
  double distance(const ob::State *a, const ob::State *b) const override {
    const double *x = a->as<StateType>()->values, *y = b->as<StateType>()->values;
    double d = 0;
    for (int j = 0; j < hash_dims; ++j)
      d += (x[j] - y[j]) * (x[j] - y[j]);
    return std::sqrt(d);
  }
};

class PushtSST {
public:
  PushtSST(const py::dict &config, std::vector<float> start, std::vector<float> goal, unsigned int seed)
      : env_(config) {
    ompl::msg::setLogLevel(ompl::msg::LOG_NONE);
    ompl::RNG::setSeed(seed);
    env_.set_world(torch::zeros({1}));
    auto info = config["experiment_info_default"].cast<py::dict>();
    auto ni = info["node_info"].cast<py::dict>();
    auto res = info["resolution"].cast<std::vector<float>>();
    TORCH_CHECK(static_cast<int>(start.size()) == n_dims && static_cast<int>(goal.size()) == n_dims,
                "start and goal need ", n_dims, " values");
    for (int j = 0; j < n_dims; ++j)
      scale_[j] = res[0] / res[j];
    n_substeps_ = ni.contains("n_substeps") ? ni["n_substeps"].cast<int>() : 10;
    max_vel_ = ni["max_agent_vel"].cast<double>();
    max_force_ = ni.contains("max_agent_force") ? ni["max_agent_force"].cast<double>() : INFINITY;
    close_right_ = !(ni.contains("open_right") && ni["open_right"].cast<bool>());
    lo_ = ni["workspace_lo"].cast<float>();
    hi_ = ni["workspace_hi"].cast<float>();
    auto radii = ni["action_radii"].cast<std::vector<float>>();
    reach_ = *std::max_element(radii.begin(), radii.end());
    K_ = kNumAgents * (ni["n_directions"].cast<int>() * static_cast<int>(radii.size()) + 1); // Environment n_succ
    edge_ = n_substeps_ * pusht_multi_physics::kDt;
    goal_node_ = env_.create_Node(goal.data());

    auto space = std::make_shared<HashDimsSpace>();
    ob::RealVectorBounds b(n_dims);
    for (int j = 0; j < n_dims; ++j) { // positions on the board, yaw +-2 pi, speeds +-max_agent_vel (rad/s: +-2)
      const bool pos = j < hash_dims && (j < 2 * kNumAgents || (j - 2 * kNumAgents) % 3 != 2);
      const bool yaw = j < hash_dims && !pos;
      double l = pos ? lo_ : yaw ? -2 * M_PI : -max_vel_, h = pos ? hi_ : yaw ? 2 * M_PI : max_vel_;
      if (j >= hash_dims && (j - hash_dims - 2 * kNumAgents) % 3 == 2 && j - hash_dims >= 2 * kNumAgents) {
        l = -2.0; // a T's yaw rate
        h = 2.0;
      }
      b.setLow(j, l * scale_[j]);
      b.setHigh(j, h * scale_[j]);
    }
    space->setBounds(b);
    auto cspace = std::make_shared<oc::RealVectorControlSpace>(space, n_cont);
    ob::RealVectorBounds cb(n_cont);
    cb.setLow(-reach_);
    cb.setHigh(reach_);
    cspace->setBounds(cb);

    ss_ = std::make_shared<oc::SimpleSetup>(cspace);
    auto si = ss_->getSpaceInformation();
    // States come from rollouts that rollout_valid accepted (or the valid start), as IGHA*'s children do.
    si->setStateValidityChecker([](const ob::State *) { return true; });
    si->setStatePropagator([this](const ob::State *s, const oc::Control *u, double, ob::State *out) {
      propagate(s->as<ob::RealVectorStateSpace::StateType>()->values,
                u->as<oc::RealVectorControlSpace::ControlType>()->values,
                out->as<ob::RealVectorStateSpace::StateType>()->values);
    });
    si->setPropagationStepSize(edge_);
    si->setMinMaxControlDuration(1, 1);

    ob::ScopedState<ob::RealVectorStateSpace> st(space);
    for (int j = 0; j < n_dims; ++j)
      st[j] = start[j] * scale_[j];
    ss_->setStartState(st);
    ss_->setGoal(std::make_shared<Goal>(si, this));
    ss_->setOptimizationObjective(std::make_shared<EdgeCost>(si, edge_));
    auto planner = std::make_shared<oc::SST>(si);
    // Selection and pruning radius = IGHA*'s resolution (scaled units are pusher px), so both search at one scale.
    const double radius = res[0];
    planner->setSelectionRadius(radius);
    planner->setPruningRadius(radius);
    planner->setGoalBias(0.05);
    ss_->setPlanner(planner);
  }

  // sst.cpp's solve_chunk (IterationCounter: iterations - 1 planner loop bodies).
  std::tuple<long long, bool, int> solve_chunk(int iterations) {
    int count = 0;
    ob::PlannerTerminationCondition ptc([&] { return ++count >= iterations; });
    const bool exact = ss_->solve(ptc) == ob::PlannerStatus::EXACT_SOLUTION;
    const int states = exact ? static_cast<int>(ss_->getSolutionPath().getStateCount()) : 0;
    return {calls_, exact, states};
  }

  int K() const { return K_; }
  double edge_duration() const { return edge_; }

  // The current solution: unscaled states, and the pusher target of each edge (for checking by replay).
  std::tuple<std::vector<std::vector<float>>, std::vector<std::vector<float>>> solution() {
    std::vector<std::vector<float>> states, targets;
    if (!ss_->haveExactSolutionPath())
      return {states, targets};
    auto &path = ss_->getSolutionPath();
    for (size_t i = 0; i < path.getStateCount(); ++i) {
      std::vector<float> pose(n_dims);
      unscale(path.getState(i)->as<ob::RealVectorStateSpace::StateType>()->values, pose.data());
      states.push_back(pose);
    }
    for (size_t i = 0; i < path.getControlCount(); ++i) {
      const double *u = path.getControl(i)->as<oc::RealVectorControlSpace::ControlType>()->values;
      std::vector<float> t(n_cont);
      for (int a = 0; a < kNumAgents; ++a) {
        const int p = pusht_multi_physics::agent_pose(a);
        t[2 * a] = std::clamp(states[i][p] + static_cast<float>(u[2 * a]), lo_, hi_);
        t[2 * a + 1] = std::clamp(states[i][p + 1] + static_cast<float>(u[2 * a + 1]), lo_, hi_);
      }
      targets.push_back(t);
    }
    return {states, targets};
  }

private:
  class Goal : public ob::Goal {
  public:
    Goal(const ob::SpaceInformationPtr &si, PushtSST *p) : ob::Goal(si), p_(p) {}
    bool isSatisfied(const ob::State *st) const override {
      float pose[n_dims];
      p_->unscale(st->as<ob::RealVectorStateSpace::StateType>()->values, pose);
      return p_->env_.reached_goal_region(p_->env_.create_Node(pose), p_->goal_node_);
    }

  private:
    PushtSST *p_;
  };
  class EdgeCost : public ob::OptimizationObjective {
  public:
    EdgeCost(const ob::SpaceInformationPtr &si, double edge) : ob::OptimizationObjective(si), edge_(edge) {}
    ob::Cost stateCost(const ob::State *) const override { return ob::Cost(0.0); }
    ob::Cost motionCost(const ob::State *, const ob::State *) const override { return ob::Cost(edge_); }

  private:
    double edge_;
  };

  void unscale(const double *s, float *pose) const {
    for (int j = 0; j < n_dims; ++j)
      pose[j] = static_cast<float>(s[j] / scale_[j]);
  }

  void propagate(const double *s, const double *u, double *out) {
    ++calls_;
    float in[n_dims], next[n_dims], target[n_cont];
    unscale(s, in);
    for (int a = 0; a < kNumAgents; ++a) {
      const int p = pusht_multi_physics::agent_pose(a);
      target[2 * a] = std::clamp(in[p] + static_cast<float>(u[2 * a]), lo_, hi_);
      target[2 * a + 1] = std::clamp(in[p + 1] + static_cast<float>(u[2 * a + 1]), lo_, hi_);
    }
    std::vector<float> inter(static_cast<size_t>(n_substeps_) * n_dims);
    float pen = 0.f, peak = 0.f;
    pusht_multi_physics::step_from_snapshot(in, target, next, n_substeps_, inter.data(), max_vel_, max_force_, &pen,
                                            &peak, nullptr, 0, close_right_);
    if (!env_.rollout_valid(next, inter.data(), pen, peak)) {
      std::copy(s, s + n_dims, out);
      return;
    }
    for (int j = 0; j < n_dims; ++j)
      out[j] = static_cast<double>(next[j]) * scale_[j];
  }

  Environment env_;
  std::shared_ptr<Node> goal_node_;
  double scale_[n_dims];
  int n_substeps_ = 10, K_ = 0;
  double max_vel_ = 0, max_force_ = INFINITY, edge_ = 0;
  bool close_right_ = true;
  float lo_ = 0, hi_ = 512, reach_ = 200;
  long long calls_ = 0;
  std::shared_ptr<oc::SimpleSetup> ss_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  py::class_<PushtSST>(mod, "SST")
      .def(py::init<const py::dict &, std::vector<float>, std::vector<float>, unsigned int>(), py::arg("config"),
           py::arg("start"), py::arg("goal"), py::arg("seed"))
      .def("solve_chunk", &PushtSST::solve_chunk)
      .def("solution", &PushtSST::solution)
      .def_property_readonly("K", &PushtSST::K)
      .def_property_readonly("edge_duration", &PushtSST::edge_duration);
}
