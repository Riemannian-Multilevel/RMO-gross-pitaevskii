# --- Tests of the drivers main and main_coarse, included by the CMakeLists.txt of the project
# The starting value 1 is normalized: energy (2/h) / (2 - 4h/3) of the Laplacian on (-1, 1)^2 with zero boundary values,
# mesh width h = 1/8
add_test(NAME starting_value COMMAND main --dimension 2 --boundary dirichlet --potential zero --beta 0 --radius 1
         --levels 5 --max-iter 1 --simple-table)
set_tests_properties(starting_value PROPERTIES PASS_REGULAR_EXPRESSION "[|] +8[.]72727272727")
