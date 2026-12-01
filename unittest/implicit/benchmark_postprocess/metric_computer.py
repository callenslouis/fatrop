import numpy as np

# abstract base class for metric computer
# for all data entries, it computes the x-metric value
class metric_computer:
    def __init__(self, name):
        self.name = name
        
    # Helper function to compute the metric
    def compute_metric(self, df):
        # compute the metric for all rows
        raise NotImplementedError
    
    def filter_df(self, df, x_value):
        # filter the dataframe to only include rows where the metric value is equal to x_value
        mask = self.compute_metric(df) == x_value
        return df[mask], mask
    
    def filter_df_range(self, df, x_min, x_max):
        # filter the dataframe to only include rows where the metric value is between x_min and x_max
        mask = (self.compute_metric(df) >= x_min) & (self.compute_metric(df) <= x_max)
        return df[mask], mask

    # compute all values of the metric
    def compute_unique_sorted_values(self, df):
        m = self.compute_metric(df)
        m = m[~np.isnan(m)]
        return np.sort(np.unique(m))
    
    # evaluate the metric on the given dataframe, returning mean and std
    def evaluate(self, df_filtered):
        m = self.compute_metric(df_filtered)
        return np.mean(m), np.std(m), m
    
    
# specific computer
class plain_df_key(metric_computer):
    def __init__(self, key):
        super().__init__(key)
        self.key = key
        
    def compute_metric(self, df):
        return df[self.key]
    
class plain_df_key_scaled_offset(metric_computer):
    def __init__(self, key, offset=0, scale=1):
        super().__init__(key)
        self.key = key
        self.offset = offset
        self.scale = scale
        
    def compute_metric(self, df):
        return (df[self.key] + self.offset) * self.scale
    
class flops_per_size(metric_computer):
    def __init__(self, flops_key):
        super().__init__(f'{flops_key} per Size')
        self.flops_key = flops_key
        
    def compute_metric(self, df):
        return df[self.flops_key] / (df['m'] * df['n'])

class area_computer(metric_computer):
    def __init__(self, relative=False):
        super().__init__('$S_\\mathrm{rel}$')
        self.relative = relative
        
    def compute_metric(self, df):
        if self.relative:
            return df['m_rel'] * df['n_rel']
        
        return df['m'] * df['n']
    
class square_root_area_computer(metric_computer):
    def __init__(self):
        super().__init__('$\\sqrt{S_\\mathrm{total}}$')
        
    def compute_metric(self, df):
        return np.sqrt(df['m'] * df['n'])

class rel_speedup_computer(metric_computer):
    def __init__(self):
        super().__init__('$\\frac{t_\\mathrm{structure} - t_\\mathrm{normal}}{t_\\mathrm{normal}}$')
        
    def compute_metric(self, df):
        return (df['t_accel'] - df['t_reform']) / df['t_reform']
    
class rel_speedup_computer_impl(metric_computer):
    def __init__(self):
        super().__init__('$\\frac{t_\\mathrm{impl} - t_\\mathrm{normal}}{t_\\mathrm{normal}}$')
        
    def compute_metric(self, df):
        return (df['t_impl'] - df['t_reform']) / df['t_reform']
    
class rel_speedup_lu_computer(metric_computer):
    def __init__(self, recursion_benchmark_data=False):
        super().__init__('$\\frac{t_\\mathrm{LU,structure} - t_\\mathrm{LU,normal}}{t_\\mathrm{LU,normal}}$')
        self.recursion_benchmark_data = recursion_benchmark_data

    def compute_metric(self, df):
        if self.recursion_benchmark_data:
            return (df['lu_accel'] - df['lu_reform']) / df['lu_reform']
        else:
            return (df['time_blocked'] - df['time_full']) / df['time_full']

class lu_relevance_computer(metric_computer):
    def __init__(self, reformulated=False):
        super().__init__('$\\frac{t_\\mathrm{LU}}{t_\\mathrm{total}}$')
        self.reformulated = reformulated

    def compute_metric(self, df):
        if self.reformulated:
            return df['lu_reform'] / df['t_reform']
        else:
            return df['lu_accel'] / df['t_accel']

class relative_difference_other_time(metric_computer):
    def __init__(self):
        super().__init__(f'$\\frac{{t_{{other,accel}} - t_{{other,reform}}}}{{t_{{other,reform}}}}$')

    def compute_metric(self, df):
        other_accel = df['t_accel'] - df['lu_accel']
        other_reform = df['t_reform'] - df['lu_reform']
        return (other_accel - other_reform) / other_reform

# number of rows of J_k (the Jacobian of the dynamics w.r.t. x_{k+1}) relative to its number of columns: the
# implicit equations f_2 and the explicit equations f_3 (the f_1 rows are path constraints in the benchmark), with
# n_f3 = n_x - n_zeta (nv = n_f2, nz = n_zeta). J_k is square if and only if n_f2 = n_zeta.
class dynamics_jacobian_ratio_computer(metric_computer):
    def __init__(self):
        super().__init__('$\\frac{n_{f_2} + n_{f_3}}{n_x}$')

    def compute_metric(self, df):
        return (df['nv'] + df['nx'] - df['nz']) / df['nx']

# share of the rows of G_u that belong to M_1, i.e. the constraints that do not depend on the auxiliary controls
# (ng = n_h + n_f1, nv = n_f2)
class row_share_computer(metric_computer):
    def __init__(self):
        super().__init__('$\\frac{n_h + n_{f_1}}{n_h + n_{f_1} + n_{f_2}}$')

    def compute_metric(self, df):
        return df['m_rel']
# number of rows of D = J_{k,zeta} (the Jacobian of the implicit dynamics equations w.r.t. the implicit states zeta_k)
# relative to its number of columns: n_f2 / n_zeta (nv / nz; the f_1 rows are path constraints in the benchmark).
# D is square iff the ratio is 1; < 1 (wide): implicit states become controls, > 1 (tall): implicit dynamics equations
# become path constraints.
class implicit_jacobian_ratio_computer(metric_computer):
    def __init__(self):
        super().__init__('$\\frac{n_{f_2}}{n_\\zeta}$')

    def compute_metric(self, df):
        return df['nv'] / df['nz']
