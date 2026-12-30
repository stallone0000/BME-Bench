#include "api.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tissue {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
constexpr int specimenSize = 10;
constexpr int driftSize = 24;
constexpr int firstFrame = specimenSize + driftSize;
constexpr double minPhase = .02, maxPhase = .48;
using Block = Eigen::Matrix<double,6,1>;

Params physical(const VectorXd& state) {
    Params p;
    for (int i = 0; i < specimenSize; ++i)
        p[i] = low[i] + state[i] * (high[i] - low[i]);
    return p;
}

struct Reading {
    int exposure, sample, channel, size;
    Block value = Block::Zero();
};

struct Prediction {
    Block signal = Block::Zero();
    Block delta = Block::Zero();
    Block offset = Block::Zero();
};

struct Likelihood {
    double logp = -std::numeric_limits<double>::infinity();
    // Precision and the first two gain moments weighted by precision.
    double precision = 0, gain = 0, gain2 = 0;
};

Likelihood mix(const Likelihood& a, const Likelihood& b) {
    if (a.logp < b.logp) return mix(b, a);
    if (!std::isfinite(b.logp)) return a;
    const double ratio = std::exp(b.logp - a.logp);
    return {a.logp + std::log1p(ratio),
            (a.precision + ratio*b.precision)/(1 + ratio),
            (a.gain + ratio*b.gain)/(1 + ratio),
            (a.gain2 + ratio*b.gain2)/(1 + ratio)};
}

Likelihood nominal(const Block& y, const Block& signal, int size, double noise) {
    const double precision = 1 / (noise * noise);
    return {-.5 * precision * (y-signal).squaredNorm() - size*std::log(noise),
            precision, precision, precision};
}

struct GainProjection {
    double power, center, perpendicular;
};

GainProjection projectGain(const Block& y, const Block& signal) {
    const double power = signal.squaredNorm();
    const double center = power > 1.e-20 ? y.dot(signal) / power : 0.;
    return {power, center, (y-center*signal).squaredNorm()};
}

// Integrate a uniform gain against an isotropic Gaussian conditional on its
// pickup scale. The gain direction is a truncated scalar normal.
Likelihood pickupAtScale(const GainProjection& projection, int size,
                         double noise, double lower, double upper) {
    const double inv = 1 / (noise*noise);
    double logp = -.5 * projection.perpendicular * inv - size*std::log(noise);
    const double spread = noise / std::sqrt(std::max(projection.power, 1.e-20));
    const double a = (lower-projection.center) / spread;
    const double b = (upper-projection.center) / spread;
    double mean, variance;
    if (b-a < .03 || a > 7.5 || b < -7.5) {
        // Quadrature in the gain interval, shortened only in a negligible tail.
        constexpr double points[] = {.0337652429,.1693953068,.3806904070,
                                     .6193095930,.8306046932,.9662347571};
        constexpr double weights[] = {.0856622462,.1803807865,.2339569673,
                                      .2339569673,.1803807865,.0856622462};
        const double best = std::clamp(projection.center, lower, upper);
        const double distance = std::abs(best-projection.center) / spread;
        const double length = spread * 64. / (std::hypot(distance, 8.) + distance);
        const double left = std::max(lower, best-length);
        const double right = std::min(upper, best+length);
        double sum = 0, first = 0, second = 0;
        for (int k = 0; k < 6; ++k) {
            const double gain = left + (right-left)*points[k];
            const double step = (gain-best) / spread;
            const double w = weights[k] * std::exp(-.5*step*(step + 2*(best-projection.center)/spread));
            sum += w;
            first += w*gain;
            second += w*gain*gain;
        }
        mean = first / sum;
        variance = std::max(0., second/sum - mean*mean);
        logp += -.5*distance*distance + std::log(sum*(right-left)/(upper-lower));
    } else {
        constexpr double inverseSqrtTwo = .7071067811865475244;
        constexpr double inverseSqrtTwoPi = .3989422804014326779;
        const double sign = a > 0. ? 1. : -1.;
        const double integral = .5*sign*(std::erfc(sign*a*inverseSqrtTwo) -
                                         std::erfc(sign*b*inverseSqrtTwo));
        const double pa = inverseSqrtTwoPi * std::exp(-.5*a*a) / integral;
        const double pb = inverseSqrtTwoPi * std::exp(-.5*b*b) / integral;
        const double standardizedMean = pa - pb;
        mean = std::clamp(projection.center + spread*standardizedMean, lower, upper);
        variance = spread*spread*std::max(0., 1 + a*pa - b*pb - standardizedMean*standardizedMean);
        logp += std::log(integral * spread / ((upper-lower)*inverseSqrtTwoPi));
    }
    return {logp, inv, inv*mean, inv*(mean*mean + variance)};
}

Likelihood pickup(const Block& y, const Block& signal, int size, double noise) {
    const bool tool = size == 6;
    const auto projection = projectGain(y, signal);
    constexpr double points[] = {.0469100770,.2307653449,.5,.7692346551,.9530899230};
    constexpr double logWeights[] = {-2.133150474,-1.430370647,-1.257217319,
                                    -1.430370647,-2.133150474};
    Likelihood result;
    for (int i = 0; i < 5; ++i) {
        const double sd = tool ? 8 + 8*points[i] : 6 + 15*points[i];
        auto term = pickupAtScale(projection, size, std::hypot(sd, noise),
                                  tool ? .98 : .2, tool ? .998 : .65);
        term.logp += logWeights[i];
        result = mix(result, term);
    }
    return result;
}

struct Terms {
    Block residualOffset = Block::Zero(), residualSignal = Block::Zero();
    double precision, gain, gain2;
};

Terms terms(const Block& y, const Block& signal, const Likelihood& l, double weight) {
    return {weight*(l.precision*y - l.gain*signal),
            weight*(l.gain*y - l.gain2*signal),
            weight*l.precision, weight*l.gain, weight*l.gain2};
}

struct Normal {
    MatrixXd h;
    VectorXd g;
    explicit Normal(int size) : h(MatrixXd::Zero(size,size)), g(VectorXd::Zero(size)) {}
};

class Fit {
public:
    explicit Fit(const Record& record)
        : data(record), frames(record.samples.size()), channels(record.sigma.size()),
          readings(frames), lower(VectorXd::Constant(firstFrame+4*frames, -INFINITY)),
          upper(VectorXd::Constant(firstFrame+4*frames, INFINITY)) {
        lower.head<specimenSize>().setZero();
        upper.head<specimenSize>().setOnes();
        for (int c = 0; c < 12; ++c) {
            lower[specimenSize + 2*c] = -7;
            upper[specimenSize + 2*c] = 7;
            lower[specimenSize + 2*c+1] = -6;
            upper[specimenSize + 2*c+1] = 6;
        }
        for (int t = 0; t < frames; ++t) {
            lower[index(t)] = minPhase;
            upper[index(t)] = maxPhase;
        }

        const int delay = readDelay();
        for (int k = 0; k < frames; ++k) {
            for (int c = 0; c < channels;) {
                const int size = c < 12 ? 6 : 3;
                const int t = c == 0 ? k-delay : c == 6 ? k+delay : k;
                if (t >= 0 && t < frames && std::isfinite(data.samples[k][c])) {
                    Reading read{t,k,c,size};
                    for (int j = 0; j < size; ++j) read.value[j] = data.samples[k][c+j]/double(data.sigma[c+j]);
                    readings[t].push_back(read);
                }
                c += size;
            }
        }
        toolPrior = std::clamp((9 + std::round((data.sigma[0]/.0009 - .8)/.12)) /
                               std::max(1, frames-12), .16, .40);
        const int duration = std::clamp((frames-48)/4, 0, 2);
        markerPrior = (5. + duration) / 24.;
        registrationPrecision = 1. / std::pow(4. + 3.*duration, 2.);
    }

    VectorXd initial() const {
        VectorXd state = VectorXd::Zero(lower.size());
        state.head<specimenSize>().setConstant(.5);
        for (int t = 0; t < frames; ++t) state[index(t)] = .25;
        return state;
    }

    MatrixXd trace(const VectorXd& state) const {
        const auto raw = simulate(data.calibration, physical(state));
        MatrixXd result(frames, channels);
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < channels; ++c)
                result(t,c) = raw.rows[t][c] / double(data.sigma[c]);
        return result;
    }

    using Derivatives = std::array<MatrixXd,specimenSize>;

    Derivatives differentiate(const VectorXd& state, const MatrixXd& raw, bool central) const {
        Derivatives derivatives;
        const double step = central ? .002 : .004;
        for (int j = 0; j < specimenSize; ++j) {
            VectorXd moved = state;
            moved[j] = std::min(1., state[j]+step);
            if (central && state[j] > step && state[j] < 1.-step) {
                moved[j] = state[j]-step;
                const MatrixXd minus = trace(moved);
                moved[j] = state[j]+step;
                derivatives[j] = (trace(moved)-minus)/(2*step);
            } else {
                if (state[j] > 1.-step) moved[j] = state[j]-step;
                derivatives[j] = (trace(moved)-raw)/(moved[j]-state[j]);
            }
        }
        return derivatives;
    }

    double evaluate(const VectorXd& state, const MatrixXd& raw, double noise,
                    Normal* normal = nullptr, const Derivatives* derivative = nullptr) const {
        double cost = 0;
        for (int t = 0; t < frames; ++t) {
            const auto predicted = predictions(state, raw, t);
            cost += exposure(t, predicted, state[index(t)], noise,
                [&](int k, const Terms& term, double lag, double direction) {
                    if (normal) accumulate(*normal, readings[t][k], predicted[k],
                                           term, lag, direction, *derivative);
                });

            for (int c = 1; c <= 3; ++c) {
                const int j = index(t)+c;
                const double previous = t ? state[j-4] : 0.;
                const double error = state[j] - .65*previous;
                cost += .5 * registrationPrecision * error*error;
                if (!normal) continue;
                normal->g[j] -= registrationPrecision * error;
                normal->h(j,j) += registrationPrecision;
                if (!t) continue;
                normal->g[j-4] += .65 * registrationPrecision * error;
                normal->h(j-4,j-4) += .65*.65 * registrationPrecision;
                normal->h(j,j-4) -= .65 * registrationPrecision;
                normal->h(j-4,j) -= .65 * registrationPrecision;
            }
        }
        return cost;
    }

    void align(VectorXd& state, const MatrixXd& raw, double noise, bool initialize) const {
        for (int t = 0; t < frames; ++t) {
            if (initialize) initializeRegistration(state, raw, t);
            const auto predicted = predictions(state, raw, t);
            const auto cost = [&](double lag) {
                return exposure(t, predicted, lag, noise, [](int, const Terms&, double, double){});
            };

            std::vector<double> seeds{state[index(t)], minPhase, maxPhase, .25};
            double squared = 0, dot = 0;
            for (size_t k = 0; k < predicted.size(); ++k) {
                const Reading& read = readings[t][k];
                if (read.size != 6) continue;
                const auto& model = predicted[k];
                const double localDot = model.delta.dot(read.value-model.offset-model.signal);
                const double localSquared = model.delta.squaredNorm();
                if (localSquared > 0.) seeds.push_back(localDot / localSquared);
                squared += localSquared;
                dot += localDot;
            }
            if (squared > 0.) seeds.push_back(dot / squared);

            double best = state[index(t)], bestCost = cost(best);
            for (double lag : seeds) {
                lag = std::clamp(lag, minPhase, maxPhase);
                const double value = cost(lag);
                if (value < bestCost) {
                    best = lag;
                    bestCost = value;
                }
            }
            state[index(t)] = best;
        }
    }

    VectorXd boundedStep(const VectorXd& state, const Normal& normal, double damping) const {
        MatrixXd h = normal.h;
        h.diagonal().array() += damping * normal.h.diagonal().array().max(1.);
        const VectorXd lo = lower-state, hi = upper-state;
        VectorXd step = VectorXd::Zero(state.size());
        std::vector<int> active(state.size(),0);
        for (int pass = 0; pass < 12; ++pass) {
            MatrixXd modified = h;
            VectorXd rhs = normal.g;
            for (int j = 0; j < state.size(); ++j) {
                if (active[j]) rhs.noalias() -= step[j] * h.col(j);
            }
            for (int j = 0; j < state.size(); ++j) {
                if (!active[j]) continue;
                modified.row(j).setZero();
                modified.col(j).setZero();
                modified(j,j) = 1;
                rhs[j] = step[j];
            }
            step = modified.ldlt().solve(rhs);
            bool changed = false;
            for (int j = 0; j < state.size(); ++j) {
                if (step[j] < lo[j]-1.e-10) {
                    step[j] = lo[j];
                    active[j] = -1;
                    changed = true;
                } else if (step[j] > hi[j]+1.e-10) {
                    step[j] = hi[j];
                    active[j] = 1;
                    changed = true;
                }
            }
            if (changed) continue;
            const VectorXd residual = normal.g - h*step;
            int release = -1;
            double worst = 1.e-8;
            for (int j = 0; j < state.size(); ++j) {
                const double violation = -active[j] * residual[j] / std::sqrt(h(j,j));
                if (violation > worst) {
                    worst = violation;
                    release = j;
                }
            }
            if (release == -1) break;
            active[release] = 0;
        }
        return step.cwiseMax(lo).cwiseMin(hi);
    }

    double posteriorPhase(const VectorXd& state, const MatrixXd& raw, int t) const {
        const auto predicted = predictions(state, raw, t);
        double information = 0;
        for (const auto& model : predicted) information += model.delta.squaredNorm();
        const int slices = std::clamp(int(4*(maxPhase-minPhase)*std::sqrt(information)), 100, 6000);
        const double step = (maxPhase-minPhase) / slices;
        const auto cost = [&](double lag) {
            return exposure(t, predicted, lag, 1., [](int, const Terms&, double, double){});
        };
        const double reference = cost(state[index(t)]);
        double moment = 0, sum = 0, peak = -std::numeric_limits<double>::infinity();
        for (int k = 0; k <= slices; ++k) {
            const double lag = minPhase + step*k;
            const double exponent = reference-cost(lag);
            if (exponent > peak) {
                const double rescale = std::exp(peak-exponent);
                moment *= rescale;
                sum *= rescale;
                peak = exponent;
            }
            const double weight = std::exp(exponent-peak) * (k==0 || k==slices ? .5 : 1.);
            moment += weight*lag;
            sum += weight;
        }
        return sum > 0 ? std::clamp(moment/sum, minPhase, maxPhase) : state[index(t)];
    }

private:
    const Record& data;
    int frames, channels;
    std::vector<std::vector<Reading>> readings;
    VectorXd lower, upper;
    double toolPrior, markerPrior, registrationPrecision;

public:
    static int index(int t) { return firstFrame + 4*t; }

private:
    int readDelay() const {
        // The interior gaps are separated from the ends of either stream.
        int best = 0, fewest = std::numeric_limits<int>::max();
        for (int delay = -2; delay <= 2; ++delay) {
            int mismatches = 0;
            for (int b = 0; b < 2; ++b) {
                const int d = b == 0 ? delay : -delay;
                for (int k : {0, 1, frames-2, frames-1}) {
                    if (k < 0 || k >= frames) continue;
                    const bool edge = k-d < 0 || k-d >= frames;
                    const bool missing = !std::isfinite(data.samples[k][6*b]);
                    mismatches += edge != missing;
                }
            }
            if (mismatches < fewest) {
                fewest = mismatches;
                best = delay;
            }
        }
        return best;
    }

    double time(int sample) const { return 2.*sample/std::max(1,frames-1) - 1.; }

    std::vector<Prediction> predictions(const VectorXd& state, const MatrixXd& raw, int t) const {
        std::vector<Prediction> result(readings[t].size());
        for (size_t k = 0; k < result.size(); ++k) {
            const auto& read = readings[t][k];
            auto& model = result[k];
            for (int j = 0; j < read.size; ++j) {
                const int c = read.channel+j;
                model.signal[j] = raw(t,c);
                model.delta[j] = (t ? raw(t-1,c) : 0.) - raw(t,c);
                model.offset[j] = read.size == 6
                    ? state[specimenSize+2*c]+time(read.sample)*state[specimenSize+2*c+1]
                    : state[index(t)+1+j];
            }
        }
        return result;
    }

    void initializeRegistration(VectorXd& state, const MatrixXd& raw, int t) const {
        const auto predicted = predictions(state, raw, t);
        for (int c = 0; c < 3; ++c) {
            std::vector<double> offsets;
            for (size_t k = 0; k < predicted.size(); ++k) {
                if (readings[t][k].size != 3) continue;
                offsets.push_back(readings[t][k].value[c] -
                                  predicted[k].signal[c] - state[index(t)]*predicted[k].delta[c]);
            }
            if (offsets.empty()) continue;
            std::sort(offsets.begin(), offsets.end());
            state[index(t)+1+c] = .5*(offsets[offsets.size()/2] + offsets[(offsets.size()-1)/2]);
        }
    }

    template<class Accumulate>
    double exposure(int t, const std::vector<Prediction>& predicted, double phase,
                    double noise, Accumulate add) const {
        const auto& reads = readings[t];
        double logp = 0;
        int tool[2], count = 0;
        for (int k = 0; k < int(reads.size()); ++k) {
            if (reads[k].size == 6) {
                tool[count++] = k;
                continue;
            }
            const auto& p = predicted[k];
            const Block signal = p.signal+phase*p.delta;
            const Block y = reads[k].value-p.offset;
            auto clean = nominal(y, signal, 3, noise);
            clean.logp += std::log1p(-markerPrior);

            // A gain-compressed marker near the clean prediction is still
            // possible, so retain both likelihoods.
            auto bad = pickup(y, signal, 3, noise);
            bad.logp += std::log(markerPrior);
            const auto combined = mix(clean,bad);
            logp += combined.logp;
            add(k, terms(y,signal,combined,1.), phase, 1.);
        }

        if (count == 0) return -logp;
        Block y[2], signal[2], alternative[2];
        Likelihood clean[2], bad[2];
        for (int j = 0; j < count; ++j) {
            const auto& p = predicted[tool[j]];
            y[j] = reads[tool[j]].value-p.offset;
            signal[j] = p.signal+phase*p.delta;
            clean[j] = nominal(y[j],signal[j],6,noise);
            if (count == 1) {
                add(tool[j], terms(y[j],signal[j],clean[j],1.), phase, 1.);
                return -logp-clean[j].logp;
            }
            alternative[j] = p.signal+(.5-phase)*p.delta;
            bad[j] = pickup(y[j],alternative[j],6,noise);
        }

        const double anyGood = std::log(toolPrior);
        const double cases[] = {clean[0].logp+clean[1].logp+std::log1p(-2*toolPrior),
                                bad[0].logp+clean[1].logp+anyGood,
                                clean[0].logp+bad[1].logp+anyGood};
        const double peak = *std::max_element(cases,cases+3);
        const double weights[] = {std::exp(cases[0]-peak), std::exp(cases[1]-peak),
                                  std::exp(cases[2]-peak)};
        const double sum = weights[0]+weights[1]+weights[2];
        for (int j = 0; j < count; ++j) {
            add(tool[j], terms(y[j],signal[j],clean[j],(weights[0]+weights[2-j])/sum),
                phase, 1.);
            add(tool[j], terms(y[j],alternative[j],bad[j],weights[j+1]/sum),
                .5-phase, -1.);
        }
        return -logp-peak-std::log(sum);
    }

    void accumulate(Normal& normal, const Reading& read, const Prediction& prediction,
                    const Terms& term, double lag, double direction,
                    const Derivatives& derivatives) const {
        if (term.precision < 1.e-16) return;
        const int t = read.exposure;
        const int phase = index(t);
        for (int j = 0; j < read.size; ++j) {
            const int c = read.channel+j;
            Eigen::Matrix<double,specimenSize+1,1> jacobian;
            for (int p = 0; p < specimenSize; ++p) {
                const auto& derivative = derivatives[p];
                jacobian[p] = (1-lag)*derivative(t,c) + (t ? lag*derivative(t-1,c) : 0.);
            }
            jacobian[specimenSize] = direction*prediction.delta[j];
            constexpr int size = specimenSize;
            normal.h.topLeftCorner<size,size>().noalias() += term.gain2*jacobian.head<size>()*jacobian.head<size>().transpose();
            normal.g.head<size>().noalias() += term.residualSignal[j]*jacobian.head<size>();
            normal.h.block<size,1>(0,phase).noalias() += term.gain2*jacobian[size]*jacobian.head<size>();
            normal.h.block<1,size>(phase,0).noalias() += term.gain2*jacobian[size]*jacobian.head<size>().transpose();
            normal.g[phase] += term.residualSignal[j]*jacobian[size];
            normal.h(phase,phase) += term.gain2*jacobian[size]*jacobian[size];
            const int offset = read.size == 6 ? specimenSize+2*c : phase+1+j;
            const double slope = time(read.sample);
            const int count = read.size == 6 ? 2 : 1;
            for (int k = 0; k < count; ++k) {
                const int row = offset+k;
                const double basis = k ? slope : 1.;
                const double cross = basis*term.gain;
                normal.g[row] += basis*term.residualOffset[j];
                normal.h.block<size,1>(0,row).noalias() += cross*jacobian.head<size>();
                normal.h.block<1,size>(row,0).noalias() += cross*jacobian.head<size>().transpose();
                normal.h(row,phase) += cross*jacobian[size];
                normal.h(phase,row) += cross*jacobian[size];
                normal.h(row,offset) += basis*term.precision;
                if (count == 2) normal.h(row,offset+1) += basis*slope*term.precision;
            }
        }
    }
};

} // namespace

Params identify(const Record& data) {
    Fit fit(data);
    VectorXd state = fit.initial();
    MatrixXd raw = fit.trace(state);

    const std::array<double,4> scales{8., 3., 1.6, 1.};
    const std::array<int,4> iterations{9, 8, 8, 17};
    for (int stage = 0; stage < int(scales.size()); ++stage) {
        const double noise = scales[stage];
        fit.align(state, raw, noise, stage==0);
        double damping = stage == 0 ? .003 : .0001;
        Fit::Derivatives derivative;
        VectorXd linearized = state;
        int lastLinearization = -3;
        for (int iter = 0; iter < iterations[stage]; ++iter) {
            const double displacement = (state-linearized).head<specimenSize>().cwiseAbs().maxCoeff();
            if (iter-lastLinearization >= 3 || displacement > .025) {
                derivative = fit.differentiate(state, raw, stage == 3 && iter == 0);
                linearized = state;
                lastLinearization = iter;
            }
            Normal normal(state.size());
            const double current = fit.evaluate(state, raw, noise, &normal, &derivative);
            bool accepted = false;
            double progress = 0;
            for (int retry = 0; retry < 8; ++retry) {
                const VectorXd step = fit.boundedStep(state, normal, damping);
                VectorXd trial = state+step;
                try {
                    MatrixXd trialRaw = fit.trace(trial);
                    const double trialCost = fit.evaluate(trial, trialRaw, noise);
                    if (trialCost < current) {
                        state = std::move(trial);
                        raw = std::move(trialRaw);
                        damping = std::max(1.e-8, damping*.25);
                        progress = current-trialCost;
                        accepted = true;
                        break;
                    }
                } catch (const std::runtime_error&) {
                    // A trial can leave the domain of the forward solve.
                }
                damping *= 8.;
            }
            if (!accepted || (iter >= 2 && progress < .0003)) break;
            if (iter < 4) fit.align(state, raw, noise, false);
        }
    }

    data.phase.resize(data.samples.size());
    for (int t = 0; t < int(data.phase.size()); ++t)
        data.phase[t] = fit.posteriorPhase(state, raw, t);
    return physical(state);
}

} // namespace tissue
