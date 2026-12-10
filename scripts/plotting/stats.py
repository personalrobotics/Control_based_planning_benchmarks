"""The result statistics: load and pad the cost curves, then the success rate (95% Bernoulli confidence interval) and
the cost statistics (shown once the success rate is above 50%). Generated code: do not edit.
"""
import os
import pickle
from collections import defaultdict

import numpy as np
import scipy.stats as st


def load_from_pickle(file_path):
    """
    Loads a dictionary from a pickle file.

    Args:
        file_path (str): Path to the pickle file.

    Returns:
        dict: Loaded dictionary.
    """
    with open(file_path, 'rb') as file:
        return pickle.load(file)


def bernoulli_confidence_test(binary_outcomes, confidence=0.95):
    """
    Perform a Bernoulli confidence interval test to see if A beats B significantly.

    Parameters:
        binary_outcomes (list): Binary outcomes (1 if A beats B, 0 otherwise).
        confidence (float): Confidence level (default is 95%).

    Returns:
        p_hat (float): Estimated probability that A beats B.
        delta (float): Confidence interval margin.
        reject_null (bool): True if we reject the null hypothesis, otherwise False.
    """
    n = len(binary_outcomes)
    if n == 0:
        raise ValueError("No data available for testing.")
    
    # Estimate p_hat
    p_hat = np.mean(binary_outcomes)

    # Compute confidence interval delta
    z = st.norm.ppf(1 - (1 - confidence) / 2)  # Z-score for confidence level
    delta = z * np.sqrt(p_hat * (1 - p_hat) / n)

    # Null hypothesis: \hat{p} - delta <= 0.5
    reject_null = (p_hat - delta > 0.5)
    # clip delta so that p_hat + delta is within 1.0 and 0.0:
    delta = min(delta, 1.0 - p_hat)
    delta = min(delta, p_hat)
    return p_hat, delta, reject_null


def variant_statistics(results_folders, variant_list, expansion_limit):
    """Load the cost curves and compute the statistics. Returns the variant_stats dict."""
    
    # -------------------------------------------------------------------------
    # Step 2: Load cost_v_expansion_list data for each variant
    # Structure: variant_data[variant] = list of cost arrays (one per test case)
    # Each cost array is shape (expansion_limit,) with cost at each expansion
    # -------------------------------------------------------------------------
    print("\n=== Loading cost data for all variants ===")
    variant_data = defaultdict(list)
    
    # Track near-meet statistics for Bi-RRT variant
    # For each test case, compute m/N where m = paths with near-meet, N = total paths
    # Then average these ratios across all test cases
    birrt_near_meet_stats = {
        "first_path_ratios": [],  # List of (has_near_meet: 0 or 1) for first valid path per case
        "best_path_ratios": [],   # List of (has_near_meet: 0 or 1) for best/last path per case
        "all_paths_ratios": []    # List of m/N ratios per case
    }
    
    for variant in variant_list:
        print(f"Loading variant: {variant}")
        
        # Scan ALL results folders for files matching this variant
        for results_folder in results_folders:
            if not os.path.exists(results_folder):
                continue
            for filename in os.listdir(results_folder):
                if not filename.endswith(".pkl") or filename.startswith("tree_snaps"):
                    continue
                
                # Extract variant from filename
                name_without_ext = filename.replace('.pkl', '')
                parts = name_without_ext.split('_')
                last_two_numeric_idx = None
                for i in range(len(parts) - 2, -1, -1):
                    if i + 1 < len(parts) and parts[i].isdigit() and parts[i + 1].isdigit():
                        last_two_numeric_idx = i
                        break
                
                if last_two_numeric_idx is None or last_two_numeric_idx + 2 >= len(parts):
                    continue
                
                file_variant = '_'.join(parts[last_two_numeric_idx + 2:])
                if file_variant != variant:
                    continue
                
                # Load the result file
                file_path = os.path.join(results_folder, filename)
                try:
                    result = load_from_pickle(file_path)
                    
                    # Track near-meet statistics for Bi-RRT variant
                    if variant == "baseline_BiRRT":
                        near_meet_vertices = result.get("near_meet_vertices", [])
                        path_cost_list = result.get("path_cost_list", [])
                        
                        if len(path_cost_list) > 0:
                            # Count UNIQUE paths and near-meets for this test case
                            # A path is unique if its cost differs from the previous path's cost
                            unique_path_count = 0
                            near_meet_count = 0
                            first_unique_idx = None
                            last_unique_idx = None
                            prev_cost = None
                            
                            for i, cost in enumerate(path_cost_list):
                                if cost < 1e8:
                                    # Check if this is a unique path (cost differs from previous)
                                    is_unique = (prev_cost is None) or (cost != prev_cost)
                                    if is_unique:
                                        unique_path_count += 1
                                        if first_unique_idx is None:
                                            first_unique_idx = i
                                        last_unique_idx = i
                                        # Check if this unique path has a near-meet
                                        if i < len(near_meet_vertices):
                                            nm = near_meet_vertices[i]
                                            if nm and nm[0] is not None and nm[1] is not None:
                                                near_meet_count += 1
                                    prev_cost = cost
                            
                            # Store m/N ratio for all unique paths in this case
                            if unique_path_count > 0:
                                ratio = near_meet_count / unique_path_count
                                birrt_near_meet_stats["all_paths_ratios"].append(ratio)
                            
                            # Check near-meet for first unique path
                            if first_unique_idx is not None:
                                has_nm = 0
                                if first_unique_idx < len(near_meet_vertices):
                                    nm = near_meet_vertices[first_unique_idx]
                                    if nm and nm[0] is not None and nm[1] is not None:
                                        has_nm = 1
                                birrt_near_meet_stats["first_path_ratios"].append(has_nm)
                            
                            # Check near-meet for best/last unique path
                            if last_unique_idx is not None:
                                has_nm = 0
                                if last_unique_idx < len(near_meet_vertices):
                                    nm = near_meet_vertices[last_unique_idx]
                                    if nm and nm[0] is not None and nm[1] is not None:
                                        has_nm = 1
                                birrt_near_meet_stats["best_path_ratios"].append(has_nm)
                    
                    # Extract cost array (same logic as in plot_speedup_vs_expansion)
                    if "cost_v_expansion_list" in result and len(result["cost_v_expansion_list"]) > 0:
                        cost_array = np.array(result["cost_v_expansion_list"])
                    elif "best_cost" in result:
                        cost_array = np.array(result["best_cost"])
                    else:
                        path_cost_list = result.get("path_cost_list", [])
                        expansion_list = result.get("expansion_list", [])
                        if len(path_cost_list) == 0 or len(expansion_list) == 0:
                            continue
                        path_cost_list = np.array(path_cost_list)
                        expansion_list = np.array(expansion_list, dtype=int)
                        max_expansions = int(expansion_list[-1]) if len(expansion_list) > 0 else 0
                        if max_expansions == 0:
                            continue
                        cost_array = np.ones(max_expansions) * 1e9
                        for idx, exp_count in enumerate(expansion_list):
                            if exp_count < max_expansions:
                                cost_array[exp_count] = path_cost_list[idx]
                    
                    # Pad or truncate to expansion_limit
                    if len(cost_array) < expansion_limit:
                        # Pad with the last valid cost (or 1e9 if no valid solution)
                        padded = np.ones(expansion_limit) * 1e9
                        padded[:len(cost_array)] = cost_array
                        # Forward-fill: use last valid cost for remaining expansions
                        if len(cost_array) > 0 and cost_array[-1] < 1e8:
                            padded[len(cost_array):] = cost_array[-1]
                        cost_array = padded
                    else:
                        cost_array = cost_array[:expansion_limit]
                    
                    variant_data[variant].append(cost_array)
                    
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
                    continue
        
        print(f"  Loaded {len(variant_data[variant])} test cases for {variant}")
    
    # Print near-meet statistics for Bi-RRT
    # Percentage = average of (m/N) ratios across all test cases
    if "baseline_BiRRT" in variant_list:
        print("\n=== Bi-RRT Near-Meet Statistics ===")
        
        first_ratios = birrt_near_meet_stats["first_path_ratios"]
        best_ratios = birrt_near_meet_stats["best_path_ratios"]
        all_ratios = birrt_near_meet_stats["all_paths_ratios"]
        
        if len(first_ratios) > 0:
            first_pct = (sum(first_ratios) / len(first_ratios)) * 100
            print(f"  First path near-meet: {first_pct:.1f}% (averaged over {len(first_ratios)} cases)")
        else:
            print(f"  First path near-meet: No valid first paths found")
        
        if len(best_ratios) > 0:
            best_pct = (sum(best_ratios) / len(best_ratios)) * 100
            print(f"  Best path (last) near-meet: {best_pct:.1f}% (averaged over {len(best_ratios)} cases)")
        else:
            print(f"  Best path (last) near-meet: No valid best paths found")
        
        if len(all_ratios) > 0:
            all_pct = (sum(all_ratios) / len(all_ratios)) * 100
            print(f"  All paths near-meet: {all_pct:.1f}% (averaged m/N over {len(all_ratios)} cases)")
    
    # -------------------------------------------------------------------------
    # Step 3: Compute success rate and cost statistics per variant
    # Success = cost < 1e8 (found a valid solution)
    # Only show cost mean/CI once success rate > 50%
    # Uses bernoulli_confidence_test from utils for success rate CI
    # -------------------------------------------------------------------------
    print("\n=== Computing statistics ===")
    
    # Expansion axis
    all_expansions = np.arange(expansion_limit)
    
    # Compute statistics for each variant
    variant_stats = {}
    
    for variant in variant_list:
        if variant not in variant_data or len(variant_data[variant]) == 0:
            print(f"  No data for variant {variant}, skipping")
            continue
        
        cost_arrays = np.array(variant_data[variant])  # shape: (num_cases, expansion_limit)
        num_cases = cost_arrays.shape[0]
        
        # Find the expansion at which each test case first finds a solution
        first_solution_exps = []
        for case_idx in range(num_cases):
            costs = cost_arrays[case_idx, :]
            valid_indices = np.where(costs < 1e8)[0]
            if len(valid_indices) > 0:
                first_solution_exps.append(valid_indices[0])
            else:
                first_solution_exps.append(float('inf'))
        first_solution_exps = np.array(first_solution_exps)
        
        # Determine which test cases are in the "first 50%" (earliest solvers)
        # Sort cases by when they first found a solution
        sorted_case_indices = np.argsort(first_solution_exps)
        num_for_50_percent = int(np.ceil(num_cases * 0.5))
        first_50_percent_cases = set(sorted_case_indices[:num_for_50_percent])
        
        print(f"  {variant}: using {num_for_50_percent} earliest-solving cases for cost statistics")
        
        # Initialize arrays
        success_rate = np.zeros(expansion_limit)
        success_ci_low = np.zeros(expansion_limit)
        success_ci_high = np.zeros(expansion_limit)
        cost_mean = np.full(expansion_limit, np.nan)
        cost_ci = np.full(expansion_limit, np.nan)
        
        # Compute success rate and cost statistics at each expansion
        # Success rate is computed from ALL cases
        # Cost stats are computed only from the first 50% cases
        for exp_idx in range(expansion_limit):
            # Get cost at this expansion for all cases
            costs_at_exp = cost_arrays[:, exp_idx]
            
            # Success = cost < 1e8 (build binary outcomes list for bernoulli_confidence_test)
            binary_outcomes = [1 if c < 1e8 else 0 for c in costs_at_exp]
            
            if sum(binary_outcomes) > 0:
                # Use bernoulli_confidence_test from utils
                p, delta, _ = bernoulli_confidence_test(binary_outcomes)
                success_rate[exp_idx] = p
                success_ci_low[exp_idx] = max(0, p - delta)
                success_ci_high[exp_idx] = min(1, p + delta)
            else:
                success_rate[exp_idx] = 0.0
                success_ci_low[exp_idx] = 0.0
                success_ci_high[exp_idx] = 0.0
            
            # Only compute cost mean/CI if success rate > 50%
            if success_rate[exp_idx] > 0.5:
                # Filter to first 50% cases only, and only those with valid cost at this expansion
                valid_costs = []
                for case_idx in first_50_percent_cases:
                    cost = costs_at_exp[case_idx]
                    if cost < 1e8:
                        valid_costs.append(cost)
                valid_costs = np.array(valid_costs)
                
                if len(valid_costs) > 1:
                    # Compute mean and 95% CI using t-interval
                    mean = float(np.mean(valid_costs))
                    stderr = st.sem(valid_costs)
                    if np.isfinite(stderr) and stderr > 0:
                        lo, hi = st.t.interval(0.95, len(valid_costs) - 1, loc=mean, scale=stderr)
                        cost_mean[exp_idx] = mean
                        cost_ci[exp_idx] = float(mean - lo)
                    else:
                        cost_mean[exp_idx] = mean
                        cost_ci[exp_idx] = 0.0
                elif len(valid_costs) == 1:
                    cost_mean[exp_idx] = float(valid_costs[0])
                    cost_ci[exp_idx] = 0.0
        
        variant_stats[variant] = {
            "success_rate": success_rate,
            "success_ci_low": success_ci_low,
            "success_ci_high": success_ci_high,
            "cost_mean": cost_mean,
            "cost_ci": cost_ci,
            "num_cases": num_cases
        }
        
        print(f"  {variant}: {num_cases} cases, final success rate: {success_rate[-1]*100:.1f}%")

    return variant_stats
