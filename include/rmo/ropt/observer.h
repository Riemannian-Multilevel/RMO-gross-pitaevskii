#ifndef RMO_ROPT_OBSERVER_H
#define RMO_ROPT_OBSERVER_H

#include <iosfwd>
#include <utility>
#include <vector>

/**
 * @file
 * @brief Observers of the iteration history of the solvers (IterationObserver, ObservableSolver).
 */
namespace rmo
{

//! Sink for the iteration history of a solver.
template <typename InfoType>
class IterationObserver
{
public:
    virtual ~IterationObserver() = default;

    //! One evaluated iterate.
    virtual void add(const InfoType&) = 0;

    //! A cycle on `level` starts; called again on every revisit in a W-cycle.
    virtual void begin_level(unsigned /*level*/) {}

    //! A cycle on `level` finished and its history should be written.
    virtual void end_level(unsigned /*level*/, std::ostream& /*os*/) {}
};


//! Forwards to several observers, in the given order. The observers are not owned.
template <typename InfoType>
class ObserverList : public IterationObserver<InfoType>
{
public:
    explicit ObserverList(std::vector<IterationObserver<InfoType>*> observers)
        : m_observers(std::move(observers))
    {}

    void add(const InfoType& info) override
    {
        for (auto* o : m_observers) o->add(info);
    }
    void begin_level(unsigned level) override
    {
        for (auto* o : m_observers) o->begin_level(level);
    }
    void end_level(unsigned level, std::ostream& os) override
    {
        for (auto* o : m_observers) o->end_level(level, os);
    }

private:
    std::vector<IterationObserver<InfoType>*> m_observers;
};


//! Mixin for solvers reporting their history. Without an observer a solver runs silently.
template <typename InfoType>
class ObservableSolver
{
public:
    void set_observer(IterationObserver<InfoType>& observer) { m_observer = &observer; }

protected:
    IterationObserver<InfoType>* m_observer = nullptr;
};

} // namespace rmo

#endif //RMO_ROPT_OBSERVER_H
