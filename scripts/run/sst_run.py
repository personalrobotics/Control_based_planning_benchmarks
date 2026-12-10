"""The SST solve loop (baseline_SST) on the C++ SST in sst.cpp.

Each chunk is one solve with IterationCounter(N * K), which runs
N * K - 1 planner iterations (sst.cpp keeps that counter), and counts as N expansions; the curve gets N entries per
chunk. Only the calls into OMPL changed: self.ss.solve(ptc) is the C++ solve_chunk, which returns the solution's
state count. The path itself is not kept (the result holds the cost curve), so a path is a placeholder list of its
length; SST has no near-meet, so those entries are [None, None]. Debug branches are dropped.
"""


class SSTRun:
    def __init__(self, cpp_sst):
        self.cpp = cpp_sst
        self.K = cpp_sst.K
        self.edge_duration = cpp_sst.edge_duration
        self.level = 0

    def run(self, max_expansion=1e9):
        # reset expansion counter
        self.expansion_counter = 0
        self.expansion_list = []
        self.path_cost_list = []
        self.path_list = []
        best_path_cost = 1e9
        best_path = []
        self.cost_v_expansion_list = []
        self.level_v_expansion_list = []
        self.gap_v_expansion_list = []
        self.near_meet_vertices = []
        N = 100
        while self.expansion_counter < max_expansion:
            self.dynamics_call_count, exact, state_count = self.cpp.solve_chunk(N * self.K)  # was self.ss.solve(ptc)
            self.expansion_counter += N
            if exact:
                best_path_cost = (state_count - 1) * self.edge_duration
                if self.path_cost_list != []:
                    if best_path_cost > self.path_cost_list[-1]:
                        self.path_cost_list.append(self.path_cost_list[-1])
                        self.path_list.append(self.path_list[-1])
                        self.expansion_list.append(self.expansion_counter)
                        # Pad with last value for N steps (we record every N iterations)
                        self.cost_v_expansion_list.extend([self.cost_v_expansion_list[-1]] * N)
                        self.level_v_expansion_list.extend([self.level_v_expansion_list[-1]] * N)
                        self.gap_v_expansion_list.extend([self.gap_v_expansion_list[-1]] * N)
                        self.near_meet_vertices.append([None, None])
                        continue
                self.path_cost_list.append(best_path_cost)
                # Pad with last value for N steps (we record every N iterations)
                self.cost_v_expansion_list.extend([best_path_cost] * N)
                best_path = [None] * state_count  # was self.reconstruct_path(path)
                self.path_list.append(best_path)
                self.level_v_expansion_list.extend([self.level] * N)
                self.gap_v_expansion_list.extend([0] * N)
                self.near_meet_vertices.append([None, None])
            else:
                if self.path_cost_list == []:
                    self.path_cost_list.append(1e9)
                    # Pad with last value for N steps (we record every N iterations)
                    self.cost_v_expansion_list.extend([1e9] * N)
                    self.level_v_expansion_list.extend([self.level] * N)
                    self.gap_v_expansion_list.extend([0] * N)
                    self.near_meet_vertices.append([None, None])
                    self.path_list.append([])
                else:
                    self.path_cost_list.append(self.path_cost_list[-1])
                    # Pad with last value for N steps (we record every N iterations)
                    self.cost_v_expansion_list.extend([self.cost_v_expansion_list[-1]] * N)
                    self.level_v_expansion_list.extend([self.level_v_expansion_list[-1]] * N)
                    self.gap_v_expansion_list.extend([self.gap_v_expansion_list[-1]] * N)
                    self.near_meet_vertices.append([None, None])
                    self.path_list.append(self.path_list[-1])
            self.expansion_list.append(self.expansion_counter)
