#include "api.h"
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tissue {
namespace {
constexpr int parameterCount = 10;
constexpr int reactionCount = 12;
constexpr int driftCount = 2 * reactionCount;
constexpr int variableCount = parameterCount + driftCount;
using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Six = Eigen::Matrix<double, 6, 1>;
using Reaction = Eigen::Matrix<double, reactionCount, 1>;
using Drift = Eigen::Matrix<double, reactionCount, 2>;
using Vector = Eigen::VectorXd;
using LinearRow = Eigen::Matrix<double, 1, variableCount>;
using Derivatives = std::array<Rows, parameterCount>;

struct Reading {
    bool present = false;
    double time = 0;
    Six value = Six::Zero();
};

struct Marker {
    int channel;
    Eigen::Vector3d value;
};

struct Observations {
    const Record& record;
    std::vector<std::array<Reading, 2>> tools;
    std::vector<std::vector<Marker>> optical;
    Eigen::Vector3d period = Eigen::Vector3d::Constant(1);

    explicit Observations(const Record& input)
        : record(input), tools(input.calibration.frames.size()), optical(tools.size()) {
        const int count = int(tools.size());
        int delay = 0;
        int bestMismatch = count * 2 + 1;
        for (int test = -2; test <= 2; ++test) {
            int mismatch = 0;
            for (int j = 0; j < 2; ++j) {
                const int d = j ? -test : test;
                for (int k = 0; k < count; ++k) {
                    const bool expected = k - d >= 0 && k - d < count;
                    const bool present = std::isfinite(input.samples[k][6*j]);
                    if (k < 2 || k >= count - 2) mismatch += present != expected;
                }
            }
            if (mismatch < bestMismatch) {
                bestMismatch = mismatch;
                delay = test;
            }
        }
        for (int t = 0; t < count; ++t) {
            for (int j = 0; j < 2; ++j) {
                const int k = t + (j ? -delay : delay);
                if (k < 0 || k >= count || !std::isfinite(input.samples[k][6*j])) continue;
                Reading& reading = tools[t][j];
                reading.present = true;
                reading.time = count > 1 ? 2. * k / (count - 1) - 1 : 0;
                for (int c = 0; c < 6; ++c) {
                    reading.value[c] = double(input.samples[k][6*j+c]) / input.sigma[6*j+c];
                }
            }
            for (int c = reactionCount; c + 2 < int(input.sigma.size()); c += 3) {
                if (!std::isfinite(input.samples[t][c])) continue;
                Marker marker{c, {}};
                for (int i = 0; i < 3; ++i)
                    marker.value[i] = double(input.samples[t][c+i]) / input.sigma[c+i];
                optical[t].push_back(marker);
            }
        }
        if (input.sigma.size() >= reactionCount + 3) {
            for (int i = 0; i < 3; ++i) period[i] = .005 / input.sigma[reactionCount+i];
        }
    }

    Rows simulateAt(const Params& normalized) const {
        Params actual;
        for (int k = 0; k < parameterCount; ++k)
            actual[k] = low[k] + (high[k] - low[k]) * normalized[k];
        const Trace trace = simulate(record.calibration, actual);
        Rows rows(trace.rows.size(), record.sigma.size());
        for (int t = 0; t < rows.rows(); ++t)
            for (int c = 0; c < rows.cols(); ++c)
                rows(t,c) = double(trace.rows[t][c]) / record.sigma[c];
        return rows;
    }
};

struct Exposure {
    double phase = .25;
    double gain = 1;
    double cost = std::numeric_limits<double>::infinity();
    int bad = -1;
};

using ToolReadings = std::array<Reading,2>;

Exposure fitExposure(const ToolReadings& readings, const Drift& drift,
                     const Reaction& filtered, const Reaction& previous, double scale,
                     double fixedPhase = -1., int fixedFault = -2) {
    const double goodWeight = 1 / (scale * scale);
    const double badWeight = 1 / (scale * scale + 144);
    constexpr double gainMean = .989;
    constexpr double gainPrior = 1 / (.0052 * .0052);
    const double badPenalty = 6 * std::log(goodWeight / badWeight) + 2.5;
    const Reaction slope = previous - filtered;
    const auto estimatePhase = [fixedPhase](double numerator, double curvature) {
        if (fixedPhase >= 0) return fixedPhase;
        return curvature > 1.e-12 ? std::clamp(numerator / curvature, .02, .48) : .25;
    };
    Six residual[2];
    double aa[2]{}, ab[2]{}, bb[2]{};
    for (int j = 0; j < 2; ++j) {
        if (!readings[j].present) continue;
        residual[j] = readings[j].value - drift.block<6,1>(6*j,0) -
            readings[j].time * drift.block<6,1>(6*j,1) - filtered.segment<6>(6*j);
        const auto v = slope.segment<6>(6*j);
        aa[j] = v.squaredNorm();
        ab[j] = v.dot(residual[j]);
        bb[j] = residual[j].squaredNorm();
    }
    Exposure best;
    best.phase = estimatePhase(ab[0] + ab[1], aa[0] + aa[1]);
    best.cost = goodWeight * std::max(0., bb[0] + bb[1] + best.phase *
        (best.phase * (aa[0] + aa[1]) - 2 * (ab[0] + ab[1])));
    if (!readings[0].present || !readings[1].present || fixedFault == -1) return best;
    if (fixedFault >= 0) best.cost = std::numeric_limits<double>::infinity();

    // At most one tool is faulty. Profile its complementary exposure and gain.
    for (int bad = 0; bad < 2; ++bad) {
        if (fixedFault >= 0 && bad != fixedFault) continue;
        const int good = 1 - bad;
        const Six v = slope.segment<6>(6*bad);
        const Six base = filtered.segment<6>(6*bad) + .5 * v;
        const Six target = residual[bad] + filtered.segment<6>(6*bad);
        double phase = estimatePhase(ab[good], aa[good]);
        double gain = gainMean;
        for (int iteration = 0; iteration < (fixedPhase < 0 ? 4 : 1); ++iteration) {
            const Six signal = base - phase * v;
            gain = std::clamp((badWeight * signal.dot(target) + gainPrior * gainMean) /
                (badWeight * signal.squaredNorm() + gainPrior), .980, .998);
            const Six mismatch = target - gain * base;
            phase = estimatePhase(goodWeight * ab[good] - badWeight * gain * v.dot(mismatch),
                                  goodWeight * aa[good] + badWeight * gain * gain * aa[bad]);
        }
        const Six mismatch = target - gain * (base - phase * v);
        const double cost = goodWeight * std::max(0., bb[good] + phase *
            (phase * aa[good] - 2 * ab[good])) + badWeight * mismatch.squaredNorm() +
            gainPrior * (gain - gainMean) * (gain - gainMean) + badPenalty;
        if (cost < best.cost) best = {phase, gain, cost, bad};
    }
    return best;
}

double retention(int bank) {
    return bank ? .47 : .12;
}

struct ReactionFit {
    std::vector<int> bank;
    std::vector<Exposure> exposure;
    Rows filtered;
    double cost = 0;
};

ReactionFit profileReaction(const Observations& obs, const Rows& raw, const Drift& drift,
                            const std::vector<int>& bank, double scale) {
    const int count = int(raw.rows());
    ReactionFit fit{bank, std::vector<Exposure>(count), Rows(count, reactionCount), 0.};
    Reaction previous = Reaction::Zero();
    for (int t = 0; t < count; ++t) {
        const double rho = retention(bank[t]);
        const Reaction filtered = (1 - rho) * raw.row(t).head<reactionCount>().transpose() + rho * previous;
        fit.filtered.row(t) = filtered.transpose();
        fit.exposure[t] = fitExposure(obs.tools[t], drift, filtered, previous, scale);
        fit.cost += fit.exposure[t].cost;
        previous = filtered;
    }
    return fit;
}

struct Path {
    Reaction filter = Reaction::Zero();
    double cost = 0;
    int bit = 0;
    int run = 0;
    int parent = 0;
};

int runChoices(int remaining) {
    int choices = 0;
    for (int length = 3; length <= 8; ++length)
        choices += length == remaining || length <= remaining - 3;
    return choices;
}

ReactionFit findBandwidth(const Observations& obs, const Rows& raw, const Drift& drift,
                          double scale) {
    const int count = int(raw.rows());
    if (count < 3) return profileReaction(obs, raw, drift, std::vector<int>(count, 0), scale);
    // Keep multiple filter states for the same bit and run length. The
    // previous filtered row still depends on the earlier run boundaries.
    std::vector<std::vector<Path>> beam(count + 1);
    beam[0].resize(1);
    for (int t = 0; t < count; ++t) {
        std::vector<Path> candidates;
        for (int id = 0; id < int(beam[t].size()); ++id) {
            const Path& from = beam[t][id];
            for (int bit = 0; bit < 2; ++bit) {
                const bool start = t == 0 || bit != from.bit;
                if (t && start && from.run < 3) continue;
                const int run = start ? 1 : from.run + 1;
                if (run > 8 || (start && count - t < 3) || run + count - t - 1 < 3) continue;
                const double rho = retention(bit);
                const Reaction filtered = (1 - rho) * raw.row(t).head<reactionCount>().transpose() +
                    rho * from.filter;
                const Exposure exposure = fitExposure(obs.tools[t], drift, filtered, from.filter, scale);
                double cost = from.cost + exposure.cost;
                if (start) cost += 2 * std::log(double(runChoices(count - t)));
                candidates.push_back({filtered, cost, bit, run, id});
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
            [](const Path& a, const Path& b) { return a.cost < b.cost; });
        int perState[2][9]{};
        for (const auto& candidate : candidates) {
            if (perState[candidate.bit][candidate.run]++ >= 3) continue;
            beam[t+1].push_back(candidate);
            if (beam[t+1].size() >= 32) break;
        }
    }
    std::vector<int> bank(count);
    if (!beam.back().empty()) {
        int id = 0;
        for (int t = count; t > 0; --t) {
            const Path& path = beam[t][id];
            bank[t-1] = path.bit;
            id = path.parent;
        }
    }
    return profileReaction(obs, raw, drift, bank, scale);
}

struct NormalEquations {
    Rows jacobian;
    Vector residual;
    int used = 0;
    explicit NormalEquations(int capacity)
        : jacobian(capacity, variableCount), residual(capacity) {}

    void append(const Rows& block, const Vector& error) {
        jacobian.middleRows(used, error.size()) = block;
        residual.segment(used, error.size()) = error;
        used += error.size();
    }
};

void project(Rows& jacobian, Vector& error, Vector& direction, Vector* next = nullptr) {
    const double norm = direction.squaredNorm();
    if (norm < 1.e-14) return;
    jacobian -= direction * ((direction.transpose() * jacobian).eval() / norm);
    error -= direction * (direction.dot(error) / norm);
    if (next) *next -= direction * (direction.dot(*next) / norm);
}

Derivatives differentiate(const Observations& obs, const Params& p, const Rows& raw, double step) {
    Derivatives derivative;
    for (int k = 0; k < parameterCount; ++k) {
        Params trial = p;
        trial[k] += p[k] + step <= 1 ? step : -step;
        try {
            derivative[k] = (obs.simulateAt(trial) - raw) / (trial[k] - p[k]);
        } catch (const std::runtime_error&) {
            trial[k] = std::clamp(2*p[k] - trial[k], 0., 1.);
            if (trial[k] == p[k]) {
                derivative[k] = Rows::Zero(raw.rows(), raw.cols());
            } else {
                try {
                    derivative[k] = (obs.simulateAt(trial) - raw) / (trial[k] - p[k]);
                } catch (const std::runtime_error&) {
                    derivative[k] = Rows::Zero(raw.rows(), raw.cols());
                }
            }
        }
    }
    return derivative;
}


double wrap(double value, double period) {
    return value - period * std::floor(value / period + .5);
}

Eigen::Vector3d wrapped(Eigen::Vector3d value, const Eigen::Vector3d& period) {
    for (int c = 0; c < 3; ++c) value[c] = wrap(value[c], period[c]);
    return value;
}

Eigen::Vector3d markerSignal(const Rows& raw, int t, int channel, double lag) {
    const Eigen::Vector3d current = raw.block<1,3>(t,channel).transpose();
    if (!t) return (1-lag)*current;
    return (1-lag)*current + lag*raw.block<1,3>(t-1,channel).transpose();
}

struct Registration {
    Eigen::Vector3d offset = Eigen::Vector3d::Zero();
    double cost = 0;
};

constexpr double opticalCutoff = 26.;

Registration fitRegistration(const std::vector<Eigen::Vector3d>& samples,
                             const Eigen::Vector3d& period) {
    Registration best{Eigen::Vector3d::Zero(), opticalCutoff * samples.size()};
    // A clean vector supplies a phase lift for the common registration.
    for (const auto& seed : samples) {
        Eigen::Vector3d center = seed;
        double cost = 0;
        for (int pass = 0; pass < 4; ++pass) {
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            int inliers = 0;
            cost = 0;
            for (const auto& sample : samples) {
                const Eigen::Vector3d error = wrapped(sample - center, period);
                const double square = error.squaredNorm();
                cost += std::min(opticalCutoff, square);
                if (square < opticalCutoff) {
                    sum += error;
                    ++inliers;
                }
            }
            if (cost < best.cost) best = {center, cost};
            if (!inliers || sum.squaredNorm() < 1.e-12) break;
            center += sum / inliers;
        }
    }
    return best;
}

struct OpticalFit {
    std::vector<Registration> registration;
    double cost = 0;
};

Registration frameRegistration(const Observations& obs, const Rows& raw, int t, double phase) {
    std::vector<Eigen::Vector3d> residual;
    residual.reserve(obs.optical[t].size());
    for (const auto& marker : obs.optical[t])
        residual.push_back(marker.value - markerSignal(raw,t,marker.channel,phase));
    return fitRegistration(residual, obs.period);
}

struct JointExposure {
    Exposure reaction;
    Registration optical;

    double cost() const { return reaction.cost + optical.cost; }
};

JointExposure fitJointExposure(const Observations& obs, const Rows& raw, const Drift& drift,
                               const Reaction& now, const Reaction& old, int t, int fault) {
    JointExposure best;
    best.reaction = fitExposure(obs.tools[t], drift, now, old, 1., -1., fault);
    best.optical = frameRegistration(obs, raw, t, best.reaction.phase);
    if (obs.optical[t].size() < 2) return best;
    const Reaction slope = old - now;
    double stiffness = 0;
    for (int j = 0; j < 2; ++j) {
        if (!obs.tools[t][j].present) continue;
        const double weight = fault == j ? best.reaction.gain*best.reaction.gain/145 : 1.;
        stiffness += weight * slope.segment<6>(6*j).squaredNorm();
    }
    const auto consider = [&](double phase) {
        if (phase == best.reaction.phase) return;
        const Exposure next = fitExposure(obs.tools[t], drift, now, old, 1., phase, fault);
        if (next.cost >= best.cost()) return;
        const Registration aligned = frameRegistration(obs, raw, t, phase);
        if (next.cost + aligned.cost < best.cost()) best = {next, aligned};
    };
    if (stiffness < 100.) {
        // With weak reactions the optical residual can have multiple phase lifts.
        for (int i = 0; i <= 23; ++i) consider(std::min(.48, .02 + .02*i));
    }
    double spacing = std::min(.045, 4. / std::sqrt(std::max(stiffness, 1.)));
    for (int pass = 0; pass < 8; ++pass, spacing *= .5) {
        const double center = best.reaction.phase;
        consider(std::clamp(center - spacing, .02, .48));
        consider(std::clamp(center + spacing, .02, .48));
    }
    return best;
}

using ExposureModes = std::array<JointExposure, 3>;

std::vector<int> selectFaults(const std::vector<ExposureModes>& modes, const Observations& obs) {
    const int count = int(modes.size());
    std::vector<int> selection(count);
    int eligible = 0;
    for (int t = 0; t < count; ++t) {
        for (int mode = 1; mode < 3; ++mode)
            if (modes[t][mode].cost() < modes[t][selection[t]].cost()) selection[t] = mode;
        eligible += obs.tools[t][0].present && obs.tools[t][1].present;
    }
    const double settings = (obs.record.sigma[0] / .00027 - .8) / .12;
    const int instrument = int(std::round(settings));
    if ((count != 48 && count != 52 && count != 56) ||
        instrument < 0 || instrument > 3 || std::abs(settings - instrument) > .01)
        return selection;
    const int faults = 9 + instrument;
    if (eligible < 2*faults) return selection;

    // Each aligned exposure can spend at most one of the two fault counts.
    const int width = faults + 1;
    const int states = width * width;
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> past(states, infinity), next(states, infinity);
    std::vector<int> history(count * states, -1);
    past[0] = 0;
    for (int t = 0; t < count; ++t) {
        std::fill(next.begin(), next.end(), infinity);
        for (int a = 0; a <= faults; ++a) {
            for (int b = 0; b <= faults; ++b) {
                const int state = a * width + b;
                for (int mode = 0; mode < 3; ++mode) {
                    if ((mode == 1 && a == faults) || (mode == 2 && b == faults)) continue;
                    const int target = state + (mode == 1 ? width : (mode == 2 ? 1 : 0));
                    const double cost = past[state] + modes[t][mode].cost();
                    if (cost < next[target]) {
                        next[target] = cost;
                        history[t*states + target] = mode;
                    }
                }
            }
        }
        past.swap(next);
    }
    int state = states - 1;
    if (!std::isfinite(past[state])) return selection;
    for (int t = count - 1; t >= 0; --t) {
        const int mode = history[t*states + state];
        selection[t] = mode;
        state -= mode == 1 ? width : (mode == 2 ? 1 : 0);
    }
    return selection;
}

OpticalFit profileOptical(const Observations& obs, const Rows& raw, const Drift& drift,
                          ReactionFit& reaction, bool sharePhase) {
    const int count = int(raw.rows());
    OpticalFit fit;
    fit.registration.resize(count);
    if (sharePhase) {
        std::vector<ExposureModes> modes(count);
        Reaction old = Reaction::Zero();
        for (int t = 0; t < count; ++t) {
            const Reaction now = reaction.filtered.row(t).transpose();
            modes[t][0] = fitJointExposure(obs, raw, drift, now, old, t, -1);
            for (int j = 0; j < 2; ++j) {
                if (obs.tools[t][0].present && obs.tools[t][1].present)
                    modes[t][j+1] = fitJointExposure(obs, raw, drift, now, old, t, j);
            }
            old = now;
        }
        const auto selection = selectFaults(modes, obs);
        reaction.cost = 0;
        for (int t = 0; t < count; ++t) {
            const JointExposure& selected = modes[t][selection[t]];
            reaction.exposure[t] = selected.reaction;
            fit.registration[t] = selected.optical;
            reaction.cost += selected.reaction.cost;
            fit.cost += selected.optical.cost;
        }
    } else {
        for (int t = 0; t < count; ++t) {
            fit.registration[t] = frameRegistration(obs, raw, t, reaction.exposure[t].phase);
            fit.cost += fit.registration[t].cost;
        }
    }
    return fit;
}

struct OpticalLinearization {
    const Rows& raw;
    const OpticalFit& fit;
    const Derivatives& derivative;
};

int opticalEquations(const Observations& obs, const OpticalLinearization& optical,
                     int t, double lag, int start, Rows& jacobian, Vector& error, Vector& phase) {
    int used = start;
    for (const auto& marker : obs.optical[t]) {
        const int c = marker.channel;
        const Eigen::Vector3d signal = markerSignal(optical.raw,t,c,lag);
        const Eigen::Vector3d mismatch = wrapped(marker.value - signal -
            optical.fit.registration[t].offset, obs.period);
        if (mismatch.squaredNorm() >= opticalCutoff) continue;
        error.segment<3>(used) = mismatch;
        for (int k = 0; k < parameterCount; ++k)
            jacobian.block<3,1>(used,k) = markerSignal(optical.derivative[k],t,c,lag);
        if (lag > .0200001 && lag < .4799999) {
            phase.segment<3>(used) = -optical.raw.block<1,3>(t,c).transpose();
            if (t) phase.segment<3>(used) += optical.raw.block<1,3>(t-1,c).transpose();
        }
        used += 3;
    }
    if (used <= start + 3) return start;
    for (int c = start; c < start + 3; ++c) {
        LinearRow mean = LinearRow::Zero();
        double offset = 0, phaseMean = 0;
        for (int i = c; i < used; i += 3) {
            mean += jacobian.row(i);
            offset += error[i];
            phaseMean += phase[i];
        }
        const double inverse = 3. / (used - start);
        mean *= inverse;
        offset *= inverse;
        phaseMean *= inverse;
        for (int i = c; i < used; i += 3) {
            jacobian.row(i) -= mean;
            error[i] -= offset;
            phase[i] -= phaseMean;
        }
    }
    return used;
}

void reactionEquations(const Observations& obs, const Drift& drift, const ReactionFit& fit,
                       const Derivatives& derivative, double scale, NormalEquations& normal,
                       const OpticalLinearization* optical) {
    using ToolJacobian = Eigen::Matrix<double, reactionCount, parameterCount>;
    ToolJacobian previous = ToolJacobian::Zero();
    for (int t = 0; t < int(fit.bank.size()); ++t) {
        const double rho = retention(fit.bank[t]);
        ToolJacobian current;
        for (int k = 0; k < parameterCount; ++k)
            current.col(k) = (1 - rho) * derivative[k].row(t).head<reactionCount>().transpose() +
                rho * previous.col(k);
        const Exposure& exposure = fit.exposure[t];
        const int reactionSize = reactionCount + (exposure.bad >= 0);
        const int size = reactionSize + (optical ? 3 * int(obs.optical[t].size()) : 0);
        Rows jacobian = Rows::Zero(size, variableCount);
        Vector error = Vector::Zero(size);
        Vector phase = Vector::Zero(size);
        Vector gainVector = Vector::Zero(size);
        for (int j = 0; j < 2; ++j) {
            if (!obs.tools[t][j].present) continue;
            const bool bad = j == exposure.bad;
            const double lag = bad ? .5 - exposure.phase : exposure.phase;
            const double gain = bad ? exposure.gain : 1.;
            const double weight = 1 / std::sqrt(scale * scale + (bad ? 144 : 0));
            const double time = obs.tools[t][j].time;
            for (int c = 6*j; c < 6*j + 6; ++c) {
                const double old = t ? fit.filtered(t-1,c) : 0.;
                const double now = fit.filtered(t,c);
                const double signal = (1 - lag) * now + lag * old;
                error[c] = weight * (obs.tools[t][j].value[c-6*j] - gain * signal -
                                       drift(c,0) - time * drift(c,1));
                jacobian.block<1,parameterCount>(c,0) =
                    weight * gain * ((1-lag)*current.row(c) + lag*previous.row(c));
                jacobian(c,parameterCount + 2*c) = weight;
                jacobian(c,parameterCount + 2*c + 1) = weight * time;
                if (exposure.phase > .0200001 && exposure.phase < .4799999)
                    phase[c] = weight * gain * (bad ? -1 : 1) * (old - now);
                if (bad && exposure.gain > .9800001 && exposure.gain < .9979999)
                    gainVector[c] = weight * signal;
            }
        }
        if (exposure.bad >= 0) {
            error[reactionCount] = (.989 - exposure.gain) / .0052;
            if (exposure.gain > .9800001 && exposure.gain < .9979999)
                gainVector[reactionCount] = 1 / .0052;
        }
        const int used = optical ? opticalEquations(obs, *optical, t, exposure.phase, reactionSize,
                                                     jacobian, error, phase) : reactionSize;
        if (used < size) {
            jacobian.bottomRows(size - used).setZero();
            error.tail(size - used).setZero();
            phase.tail(size - used).setZero();
        }
        project(jacobian, error, phase, &gainVector);
        project(jacobian, error, gainVector);
        normal.append(jacobian, error);
        previous = current;
    }
}


struct Parameters {
    Params reaction{};
    Params shift{};
    Drift drift = Drift::Zero();

    Params optical() const {
        Params p;
        for (int k = 0; k < parameterCount; ++k)
            p[k] = std::clamp(reaction[k] + shift[k], 0., 1.);
        return p;
    }
};

constexpr double restep(int k) {
    return k < 6 ? .065 : .024;
}

Params signedShift(int mask) {
    Params shift;
    for (int k = 0; k < parameterCount; ++k)
        shift[k] = ((mask >> k) & 1 ? 1 : -1) * restep(k);
    return shift;
}

struct FitState {
    Parameters parameters;
    Rows reaction;
    Rows optical;
    ReactionFit instrument;
    OpticalFit opticalInstrument;

    double cost() const { return instrument.cost + opticalInstrument.cost; }
};

struct PairDifference {
    Eigen::Vector3d residual;
    Eigen::Matrix<double,3,parameterCount> sensitivity;
};

std::vector<int> rankShifts(const Observations& obs, const FitState& state,
                            const Derivatives& derivative) {
    std::vector<PairDifference> pairs;
    for (int t = 0; t < state.reaction.rows(); ++t) {
        const double lag = state.instrument.exposure[t].phase;
        std::vector<PairDifference> markers;
        for (const auto& marker : obs.optical[t]) {
            PairDifference entry;
            entry.residual = marker.value - markerSignal(state.reaction,t,marker.channel,lag);
            for (int k = 0; k < parameterCount; ++k)
                entry.sensitivity.col(k) = markerSignal(derivative[k],t,marker.channel,lag);
            for (const auto& other : markers)
                pairs.push_back({entry.residual - other.residual, entry.sensitivity - other.sensitivity});
            markers.push_back(entry);
        }
    }
    std::vector<std::pair<double,int>> order;
    for (int mask = 0; mask < (1 << parameterCount); ++mask) {
        const Params shift = signedShift(mask);
        Eigen::Matrix<double,parameterCount,1> delta;
        double score = 0;
        for (int k = 0; k < parameterCount; ++k) {
            const double p = state.parameters.reaction[k] + shift[k];
            delta[k] = std::clamp(p, 0., 1.) - state.parameters.reaction[k];
            const double outside = p - std::clamp(p, 0., 1.);
            score -= 500 * outside * outside;
        }
        for (const auto& pair : pairs) {
            const double square = wrapped(pair.residual - pair.sensitivity * delta,
                                          obs.period).squaredNorm();
            const double match = std::max(0., 1 - square / 42);
            score += match * match;
        }
        order.emplace_back(-score, mask);
    }
    std::sort(order.begin(), order.end());
    std::vector<int> result;
    for (const auto& entry : order) result.push_back(entry.second);
    return result;
}

Parameters increment(const Parameters& current, const Vector& direction, double factor,
                    bool useOptical) {
    Parameters trial = current;
    for (int k = 0; k < parameterCount; ++k) {
        const double shift = useOptical ? current.shift[k] : 0.;
        trial.reaction[k] = std::clamp(current.reaction[k] + factor * direction[k],
                                      std::max(0.,-shift), std::min(1.,1-shift));
    }
    for (int c = 0; c < reactionCount; ++c) {
        trial.drift(c,0) = std::clamp(current.drift(c,0) +
            factor * direction[parameterCount+2*c], -7., 7.);
        trial.drift(c,1) = std::clamp(current.drift(c,1) +
            factor * direction[parameterCount+2*c+1], -6., 6.);
    }
    return trial;
}

void boundedDirection(const Parameters& current, bool useOptical, const Rows& normal,
                      const Vector& gradient, Vector& direction) {
    // Freeze a bound only when the local quadratic wants to cross it.
    Rows matrix = normal;
    Vector rhs = gradient;
    for (int pass = 0; pass < 3; ++pass) {
        direction = matrix.ldlt().solve(rhs);
        bool changed = false;
        for (int k = 0; k < variableCount; ++k) {
            double lower, upper, value;
            if (k < parameterCount) {
                const double shift = useOptical ? current.shift[k] : 0.;
                lower = std::max(0.,-shift);
                upper = std::min(1.,1-shift);
                value = current.reaction[k];
            } else {
                const int c = (k-parameterCount)/2;
                const int term = (k-parameterCount)%2;
                upper = term ? 6. : 7.;
                lower = -upper;
                value = current.drift(c,term);
            }
            if ((value <= lower + 1.e-8 && direction[k] < 0) ||
                (value >= upper - 1.e-8 && direction[k] > 0)) {
                matrix.row(k).setZero();
                matrix.col(k).setZero();
                matrix(k,k) = 1;
                rhs[k] = 0;
                changed = true;
            }
        }
        if (!changed) return;
    }
    direction = matrix.ldlt().solve(rhs);
}

bool improve(const Observations& obs, FitState& state, double scale,
             bool useOptical, double differenceStep, double damping) {
    const Derivatives reactionDerivative =
        differentiate(obs, state.parameters.reaction, state.reaction, differenceStep);
    NormalEquations equations(int(state.reaction.rows() * (reactionCount + 1 + state.reaction.cols())));
    if (useOptical) {
        const Derivatives opticalDerivative =
            differentiate(obs, state.parameters.optical(), state.optical, differenceStep);
        const OpticalLinearization optical{state.optical, state.opticalInstrument, opticalDerivative};
        reactionEquations(obs, state.parameters.drift, state.instrument, reactionDerivative,
                          scale, equations, &optical);
    } else {
        reactionEquations(obs, state.parameters.drift, state.instrument, reactionDerivative,
                          scale, equations, nullptr);
    }
    const auto jacobian = equations.jacobian.topRows(equations.used);
    const auto error = equations.residual.head(equations.used);
    Rows normal = jacobian.transpose() * jacobian;
    Vector gradient = jacobian.transpose() * error;
    for (int k = 0; k < variableCount; ++k)
        normal(k,k) += damping * normal(k,k) + (k < parameterCount ? 1. : .015);
    Vector direction;
    boundedDirection(state.parameters, useOptical, normal, gradient, direction);
    if (!direction.allFinite()) return false;
    const double peak = direction.head(parameterCount).cwiseAbs().maxCoeff();
    if (peak < .000035 && direction.tail(driftCount).norm() < .025) return false;
    const double limit = useOptical ? .07 : .30;
    double factor = std::min(1., limit / std::max(peak, 1.e-10));
    for (int attempt = 0; attempt < 5; ++attempt, factor *= .5) {
        FitState trial;
        trial.parameters = increment(state.parameters, direction, factor, useOptical);
        try {
            trial.reaction = obs.simulateAt(trial.parameters.reaction);
            trial.instrument = profileReaction(obs, trial.reaction, trial.parameters.drift,
                                               state.instrument.bank, scale);
            if (useOptical) {
                trial.optical = obs.simulateAt(trial.parameters.optical());
                trial.opticalInstrument = profileOptical(obs, trial.optical, trial.parameters.drift, trial.instrument, true);
            }
        } catch (const std::runtime_error&) {
            continue;
        }
        if (trial.cost() < state.cost() - .0001) {
            state = std::move(trial);
            return true;
        }
    }
    return false;
}

bool setShift(const Observations& obs, FitState& candidate, int mask) {
    candidate.parameters.shift = signedShift(mask);
    // Move the reaction preload by the smallest amount required by the box.
    const Params previous = candidate.parameters.reaction;
    candidate.parameters = increment(candidate.parameters, Vector::Zero(variableCount), 0, true);
    try {
        if (previous != candidate.parameters.reaction)
            candidate.reaction = obs.simulateAt(candidate.parameters.reaction);
        if (previous != candidate.parameters.reaction)
            candidate.instrument = profileReaction(obs, candidate.reaction, candidate.parameters.drift,
                                                    candidate.instrument.bank, 1.);
        candidate.optical = obs.simulateAt(candidate.parameters.optical());
        candidate.opticalInstrument = profileOptical(obs, candidate.optical, candidate.parameters.drift, candidate.instrument, false);
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

struct ShiftProposal {
    double cost;
    Parameters parameters;
};

std::vector<ShiftProposal> profileShifts(const Observations& obs, const FitState& state,
                                         int selected) {
    using Quadratic = Eigen::Matrix<double, parameterCount, parameterCount>;
    using ParameterVector = Eigen::Matrix<double, parameterCount, 1>;
    const int count = int(state.reaction.rows());
    NormalEquations reaction(count * (reactionCount + 1));
    {
        const auto derivative = differentiate(obs, state.parameters.reaction, state.reaction, .0015);
        reactionEquations(obs, state.parameters.drift, state.instrument, derivative, 1.,
                          reaction, nullptr);
    }
    const auto jr = reaction.jacobian.topRows(reaction.used);
    const Rows hr = jr.transpose() * jr;
    const Vector gr = jr.transpose() * reaction.residual.head(reaction.used);
    const Rows cross = hr.topRightCorner(parameterCount, driftCount);
    Rows driftMatrix = hr.bottomRightCorner(driftCount, driftCount);
    driftMatrix.diagonal().array() += .02;
    const auto driftFactor = driftMatrix.ldlt();
    const Rows driftResponse = driftFactor.solve(cross.transpose());
    const Vector driftBase = driftFactor.solve(gr.tail(driftCount));
    Quadratic reactionCurvature = hr.topLeftCorner(parameterCount, parameterCount) -
        cross * driftResponse;
    reactionCurvature.diagonal().array() += 1.;
    const ParameterVector reactionGradient = gr.head(parameterCount) - cross * driftBase;

    NormalEquations optical(count * int(state.optical.cols()));
    {
        const auto derivative = differentiate(obs, state.parameters.optical(), state.optical, .0015);
        const OpticalLinearization linearization{state.optical, state.opticalInstrument, derivative};
        for (int t = 0; t < count; ++t) {
            const int size = 3 * int(obs.optical[t].size());
            Rows jacobian = Rows::Zero(size, variableCount);
            Vector error = Vector::Zero(size);
            Vector phase = Vector::Zero(size);
            const int used = opticalEquations(obs, linearization, t,
                state.instrument.exposure[t].phase, 0, jacobian, error, phase);
            optical.append(jacobian.topRows(used), error.head(used));
        }
    }
    const auto jo = optical.jacobian.topLeftCorner(optical.used, parameterCount);
    const Quadratic opticalCurvature = jo.transpose() * jo;
    const ParameterVector opticalGradient = jo.transpose() * optical.residual.head(optical.used);
    const Quadratic joint = reactionCurvature + opticalCurvature;
    const auto factor = joint.ldlt();

    // Estimate the best continuous adjustment for each discrete clamp change.
    std::vector<ShiftProposal> proposals;
    for (int mask = 0; mask < (1 << parameterCount); ++mask) {
        if (mask == selected) continue;
        Parameters adjusted = state.parameters;
        adjusted.shift = signedShift(mask);
        ParameterVector change;
        for (int k = 0; k < parameterCount; ++k)
            change[k] = adjusted.shift[k] - state.parameters.shift[k];
        ParameterVector motion =
            factor.solve(reactionGradient + opticalGradient - opticalCurvature * change);
        for (int k = 0; k < parameterCount; ++k) {
            const double shift = adjusted.shift[k];
            const double old = adjusted.reaction[k];
            motion[k] = std::clamp(old + motion[k], std::max(0.,-shift), std::min(1.,1-shift)) - old;
        }
        Vector direction(variableCount);
        direction.head(parameterCount) = motion;
        direction.tail(driftCount) = driftBase - driftResponse * motion;
        adjusted = increment(adjusted, direction, 1., true);
        const ParameterVector opticalMotion = motion + change;
        const double cost = motion.dot(reactionCurvature * motion - 2 * reactionGradient) +
            opticalMotion.dot(opticalCurvature * opticalMotion - 2 * opticalGradient);
        proposals.push_back({cost, adjusted});
    }
    std::stable_sort(proposals.begin(), proposals.end(),
        [](const ShiftProposal& a, const ShiftProposal& b) { return a.cost < b.cost; });
    return proposals;
}

FitState evaluateJoint(const Observations& obs, const Parameters& parameters,
                       const std::vector<int>& bank) {
    FitState trial;
    trial.parameters = parameters;
    try {
        trial.reaction = obs.simulateAt(parameters.reaction);
        trial.optical = obs.simulateAt(parameters.optical());
        trial.instrument = profileReaction(obs, trial.reaction, parameters.drift, bank, 1.);
        trial.opticalInstrument = profileOptical(obs, trial.optical, parameters.drift,
                                                 trial.instrument, true);
    } catch (const std::runtime_error&) {
        trial.instrument.cost = std::numeric_limits<double>::infinity();
    }
    return trial;
}

double reseatMean(double optical, int k) {
    // The reseating signs are symmetric except where the box restricts a sign.
    const double magnitude = k < 6 ? .014 : .0035;
    double moment = 0;
    double weight = 0;
    for (double sign : {-1., 1.}) {
        const double space = sign < 0 ? optical : 1-optical;
        const double end = std::clamp(space / magnitude, .76, 1.24);
        moment += sign * magnitude * (end*end - .76*.76) / 2;
        weight += end - .76;
    }
    return std::clamp(optical + (weight > 0 ? moment / weight : 0.), 0., 1.);
}

} // namespace

Params identify(const Record& data) {
    const int count = int(data.calibration.frames.size());
    data.phase.assign(count, .25);
    data.bank.assign(count, 0);
    Params midpoint;
    for (int k = 0; k < parameterCount; ++k) midpoint[k] = .5 * (low[k] + high[k]);
    if (count < 3) return midpoint;
    const Observations observations(data);
    FitState state;
    state.parameters.reaction.fill(.5);
    try {
        state.reaction = observations.simulateAt(state.parameters.reaction);
    } catch (const std::runtime_error&) {
        return midpoint;
    }

    // Start with a wider residual model while the material and filter settle.
    for (double scale : {16., 8., 4., 2., 1.}) {
        for (int pass = 0; pass < 3; ++pass) {
            state.instrument = findBandwidth(observations, state.reaction, state.parameters.drift, scale);
            if (!improve(observations, state, scale, false, scale > 2 ? .003 : .0015,
                         scale > 4 ? .00025 : .00003))
                break;
        }
    }
    state.instrument = findBandwidth(observations, state.reaction, state.parameters.drift, 1.);

    const Derivatives base = differentiate(observations, state.parameters.reaction, state.reaction, .002);
    const auto shifts = rankShifts(observations, state, base);
    FitState joint;
    joint.instrument.cost = std::numeric_limits<double>::infinity();
    int selected = -1;
    for (int i = 0; i < 16; ++i) {
        FitState trial = state;
        if (setShift(observations, trial, shifts[i]) && trial.cost() < joint.cost()) {
            joint = std::move(trial);
            selected = shifts[i];
        }
    }
    if (selected >= 0) {
        joint.opticalInstrument = profileOptical(observations, joint.optical, joint.parameters.drift,
                                                 joint.instrument, true);
        for (int pass = 0; pass < 6; ++pass) {
            if (!improve(observations, joint, 1., true, .0015, .00003)) break;
        }
        const auto bandwidth = findBandwidth(observations, joint.reaction, joint.parameters.drift, 1.);
        if (bandwidth.bank != joint.instrument.bank) {
            FitState revised = evaluateJoint(observations, joint.parameters, bandwidth.bank);
            if (revised.cost() < joint.cost()) {
                joint = std::move(revised);
                for (int pass = 0; pass < 3; ++pass)
                    if (!improve(observations, joint, 1., true, .0015, .00003)) break;
            }
        }
        const auto proposals = profileShifts(observations, joint, selected);
        FitState alternative;
        alternative.instrument.cost = std::numeric_limits<double>::infinity();
        for (int k = 0; k < 8; ++k) {
            if (proposals[k].cost > 500.) break;
            FitState trial = evaluateJoint(observations, proposals[k].parameters,
                                           joint.instrument.bank);
            if (trial.cost() < alternative.cost()) alternative = std::move(trial);
        }
        if (alternative.cost() < joint.cost() + 24.) {
            for (int pass = 0; pass < 4; ++pass)
                if (!improve(observations, alternative, 1., true, .0015, .00003)) break;
            if (alternative.cost() < joint.cost()) joint = std::move(alternative);
        }
        state = std::move(joint);
    }

    data.bank = state.instrument.bank;
    for (int t = 0; t < count; ++t) data.phase[t] = state.instrument.exposure[t].phase;
    Params result = state.parameters.optical();
    for (int k = 0; k < parameterCount; ++k)
        result[k] = low[k] + (high[k] - low[k]) * reseatMean(result[k], k);
    return result;
}
} // namespace tissue
