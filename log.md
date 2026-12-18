# Matmul precision highest --> high

## Conformix
Case                Base (s)   Opt (s)  Speedup
------------------------------------------------
foldswitch_110        138.26    175.32    0.79x
P0205_271             170.95    191.50    0.89x
domainmotion_417      215.86    220.55    0.98x


## e2e_untwisted_vs_baseline
Case               Match   Base (s)   Opt (s)  Speedup  Details
------------------------------------------------------------------------
foldswitch_110     PASS       74.73     88.73    0.84x  rmsd=0.043A npz_err=0.0081
P0205_271          PASS       85.90     79.88    1.08x  rmsd=0.082A npz_err=0.0059
domainmotion_417   PASS      105.39    113.38    0.93x  rmsd=0.065A npz_err=0.0071

## helpers_vs_baseline
Helper / Layer                     Match     Max Err  Orig (ms)   Opt (ms)   Speedup
-------------------------------------------------------------------------------------
weighted_rigid_align (no_grad)     PASS     0.00e+00       2.75       2.63     1.05x
weighted_rigid_align (grad)        PASS     0.00e+00       4.10       4.16     0.98x
smooth_lddt_loss                   PASS     0.00e+00       0.73       0.72     1.02x
TriangleMultiplicationOutgoing     PASS     0.00e+00       2.94       2.94     1.00x
TriangleAttentionStartingNode      PASS     0.00e+00       4.25       3.62     1.17x
AttentionPairBias                  PASS     0.00e+00       0.57       0.57     1.01x
OuterProductMean                   PASS     0.00e+00       2.51       2.53     0.99x
smc_utils.normalize_weights        PASS     0.00e+00       0.16       0.17     0.98x

------------------------------------------------------------------------------
# Replace manual attention calculation

## Conformix
Case                Base (s)   Opt (s)  Speedup
------------------------------------------------
foldswitch_110        138.26    136.44    1.01x
P0205_271             170.95    180.63    0.95x
domainmotion_417      215.86    213.13    1.01x

## Untwisted
Case               Match   Base (s)   Opt (s)  Speedup  Details
------------------------------------------------------------------------
foldswitch_110     PASS       74.73     77.80    0.96x  rmsd=0.046A npz_err=0.0102
P0205_271          PASS       85.90     97.51    0.88x  rmsd=0.080A npz_err=0.0054
domainmotion_417   PASS      105.39    114.96    0.92x  rmsd=0.069A npz_err=0.0066

## Helpers
Helper / Layer                     Match     Max Err  Orig (ms)   Opt (ms)   Speedup
-------------------------------------------------------------------------------------
weighted_rigid_align (no_grad)     PASS     0.00e+00       2.78       2.72     1.02x
weighted_rigid_align (grad)        PASS     0.00e+00       4.31       4.34     0.99x
smooth_lddt_loss                   PASS     0.00e+00       0.76       0.74     1.02x
TriangleMultiplicationOutgoing     PASS     0.00e+00       2.95       2.95     1.00x
TriangleAttentionStartingNode      PASS     0.00e+00       3.95       3.63     1.09x
AttentionPairBias                  PASS     0.00e+00       0.51       0.51     0.99x
OuterProductMean                   PASS     0.00e+00       2.56       2.51     1.02x
smc_utils.normalize_weights        PASS     0.00e+00       0.17       0.17     0.99x

------------------------------------------------------------------------------