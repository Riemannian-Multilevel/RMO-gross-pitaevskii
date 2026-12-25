# --- Tests of the drivers main and main_coarse, included by the CMakeLists.txt of the project
# Laplacian on (-1, 1) with zero values at both ends, mesh width h = 1/32: the energy at the end is half the smallest
# eigenvalue 6/h^2 (1 - cos(pi h/2)) / (2 + cos(pi h/2))
add_test(NAME dirichlet_1d COMMAND main --dimension 1 --boundary dirichlet --potential zero --beta 0 --radius 1
         --levels 7 --max-iter 100 --tol-residual 1e-10 --tol-inner-a 1e-10 --simple-table)
set_tests_properties(dirichlet_1d PROPERTIES
                     PASS_REGULAR_EXPRESSION "[|] +1[.]23394829415")
