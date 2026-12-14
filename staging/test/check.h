#ifndef RMO_TEST_CHECK_H
#define RMO_TEST_CHECK_H

#include <algorithm>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

/**
 * @file
 * @brief Test harness shared by the tests: CheckReport prints one PASS/FAIL line per check and counts the
 * failures, run_tests() turns the report and uncaught exceptions into the exit code.
 */
namespace rmo::test
{

//! Exit code that ctest reports as a skipped test (SKIP_RETURN_CODE).
constexpr int skip_code = 77;

//! @p x in scientific notation with 2 digits, for the details of a check.
inline std::string sci(double x)
{
    std::ostringstream ss;
    ss << std::scientific << std::setprecision(2) << x;
    return ss.str();
}

//! The larger of @p acc and @p e, or NaN if either is NaN. std::max(acc, NaN) returns acc, so an error that is NaN
//! would vanish from a running maximum and its check would pass.
inline double max_or_nan(double acc, double e)
{
    return std::isnan(e) ? e : std::max(acc, e);
}

//! The smaller of @p acc and @p e, or NaN if either is NaN (see max_or_nan()).
inline double min_or_nan(double acc, double e)
{
    return std::isnan(e) ? e : std::min(acc, e);
}

//! Throws if one of the options @p names is given on the command line (@p vm: a po::variables_map): a test registers
//! it but does not use it.
template <typename VariablesMap>
void reject_given(const VariablesMap& vm, std::initializer_list<const char*> names)
{
    for (const char* name : names) {
        if (vm.count(name) && !vm[name].defaulted()) {
            throw std::invalid_argument(std::string("--") + name + " is not used by this test");
        }
    }
}

//! Prints one line per check and counts the failures.
class CheckReport
{
public:
    explicit CheckReport(std::ostream& out = std::cout) : out(out) {}

    //! Prints "PASS  name  (detail)" or "FAIL  name  (detail)" and returns @p ok.
    bool check(bool ok, std::string_view name, std::string_view detail = {})
    {
        print(ok ? "PASS  " : "FAIL  ", name, detail);
        n_failed += !ok;
        return ok;
    }

    //! Prints "INFO  name  (detail)": a reported value that is not checked.
    void info(std::string_view name, std::string_view detail = {})
    {
        print("INFO  ", name, detail);
    }

    //! Prints the summary and returns the exit code: 0 if all checks passed, 1 otherwise.
    int finish() const
    {
        out << (n_failed ? std::to_string(n_failed) + " check(s) failed" : "all checks passed") << std::endl;
        return n_failed ? 1 : 0;
    }

private:
    void print(std::string_view tag, std::string_view name, std::string_view detail)
    {
        out << tag << name;
        if (!detail.empty()) {
            out << "  (" << detail << ")";
        }
        out << "\n";
    }

    std::ostream& out;
    unsigned n_failed = 0;
};

//! Runs @p tests on a CheckReport and returns the exit code; an uncaught exception is a failed check.
template <typename Tests>
int run_tests(Tests&& tests)
{
    CheckReport report;
    try {
        tests(report);
    }
    catch (const std::exception& e) {
        report.check(false, "uncaught exception", e.what());
    }
    return report.finish();
}

} // namespace rmo::test

#endif // RMO_TEST_CHECK_H
