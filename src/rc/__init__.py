"""Storm-time ring current dynamics: data access, event tables, the output-error estimator,
bootstrap inference and synthetic indices.

Modules
  data        paths, the 5-min analysis base and the F10.7 series
  events      forcing-selected event tables and the common forcing range
  estimator   output-error estimator of the Burton-type model (variable projection, numba kernels)
  inference   panels on disk, event bootstrap, decision rule, out-of-event RMSE
  synthetic   synthetic indices built on the real forcing (Gaussian or transplanted residual noise)
  analysis    shared helpers of the analysis scripts (output folder, grouped fits, ratios, F10.7 groups)
"""
