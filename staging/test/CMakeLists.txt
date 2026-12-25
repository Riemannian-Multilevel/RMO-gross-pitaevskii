# --- Tests of the drivers main and main_coarse, included by the CMakeLists.txt of the project
# Laplacian on (-1, 1) with zero values at both ends, mesh width h = 1/32: the energy at the end is half the smallest
# eigenvalue 6/h^2 (1 - cos(pi h/2)) / (2 + cos(pi h/2))
add_test(NAME dirichlet_1d COMMAND main --dimension 1 --boundary dirichlet --potential zero --beta 0 --radius 1
         --levels 7 --max-iter 100 --tol-residual 1e-10 --tol-inner-a 1e-10 --simple-table)
set_tests_properties(dirichlet_1d PROPERTIES
                     PASS_REGULAR_EXPRESSION "[|] +1[.]23394829415")

# Multilevel cycle: coarse marker and residual of every iterate on the finest level, compared with a stored run.
# An error in the cycle changes these, but not the final energy.
set(cycle_markers   " " " " " " "[*]" " " " " " " "[*]" " ")
set(cycle_residuals 1.4431e.01 1.3613e.01 7.3361e.00 4.3401e.00 2.4236e.00 1.4406e.00 9.2109e-01 7.8515e-01 5.0733e-01)
set(cycle_rows "")
set(iter 0)
foreach(marker residual IN ZIP_LISTS cycle_markers cycle_residuals)
    string(APPEND cycle_rows "[|] +${iter} [|] +6 [|] +${marker} *[|] +[0-9]+ [|] +${residual} .*")
    math(EXPR iter "${iter} + 1")
endforeach()
add_test(NAME cycle COMMAND main_coarse --multilevel 6,5,4 --potential optical_lattice --boundary dirichlet
         --radius 11 --beta 1000 --line-search --kappa 0.45 --transport mass_adjoint
         --tol-inner 1e-12 --tol-inner-a 1e-12 --max-iter 8 --simple-table)
set_tests_properties(cycle PROPERTIES PASS_REGULAR_EXPRESSION "${cycle_rows}")

# A coarse cycle without an accepted step is discarded ("-"), not reported as a coarse correction ("*")
add_test(NAME cycle_no_coarse_step COMMAND main_coarse --multilevel 5,4 --max-coarse-iter 0 --kappa 0.1 --max-iter 6
         --simple-table)
set_tests_properties(cycle_no_coarse_step PROPERTIES
                     PASS_REGULAR_EXPRESSION "[|] +- +[|]" FAIL_REGULAR_EXPRESSION "[|] +[*] +[|]")
