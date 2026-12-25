# --- Tests of the drivers main and main_coarse, included by the CMakeLists.txt of the project
# The starting value 1 is normalized: energy (2/h) / (2 - 4h/3) of the Laplacian on (-1, 1)^2 with zero boundary values,
# mesh width h = 1/8
add_test(NAME starting_value COMMAND main --dimension 2 --boundary dirichlet --potential zero --beta 0 --radius 1
         --levels 5 --max-iter 1 --simple-table)
set_tests_properties(starting_value PROPERTIES PASS_REGULAR_EXPRESSION "[|] +8[.]72727272727")

# Malformed level lists are rejected
add_test(NAME multilevel_list COMMAND main_coarse --multilevel 5x,4 --max-iter 1)
set_tests_properties(multilevel_list PROPERTIES PASS_REGULAR_EXPRESSION "not a list of levels")
add_test(NAME multilevel_list_spaces COMMAND main_coarse --multilevel 5, 4 --max-iter 1)
set_tests_properties(multilevel_list_spaces PROPERTIES PASS_REGULAR_EXPRESSION "too many positional options")
