/**
 * Self-checking tests for the G.711 Appendix I PLC at 8K, 16K and 48K.
 * Copyright (C) 2026, Ampersand project contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *
 * Usage: plc-tests [dump-file]
 * With a dump file, the output samples of every run are written to it
 * (one per line) so that two builds can be compared.
 */
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <vector>

#include "itu-g711-plc/Plc.h"

using namespace std;
using namespace kc1fsz;

static FILE* dumpFile = nullptr;

// 160 Hz is an integer period at every rate (50, 100, 300 samples) and
// inside the PLC's 66-200 Hz pitch range.
static const unsigned F0 = 160;
static const unsigned FRAMES = 40;

// Frame pattern: true = lost
static bool isLost(unsigned f) {
    return f == 20 || f == 25 || f == 26 || f >= 31;
}

// A periodic, voice-like signal: F0 and its harmonics up to 40% of the
// sample rate, falling off at 1/h. At 48K this reaches 19.2 kHz.
static vector<int16_t> makeHarmonics(unsigned rate, unsigned len) {
    vector<double> x(len, 0);
    double peak = 0;
    for (unsigned i = 0; i < len; i++) {
        double s = 0;
        for (unsigned h = 1; h * F0 < 0.4 * rate; h++)
            s += (1.0 / h) * sin(2.0 * numbers::pi * h * F0 * i / rate + 0.7 * h);
        x[i] = s;
        peak = max(peak, fabs(s));
    }
    vector<int16_t> out(len);
    for (unsigned i = 0; i < len; i++)
        out[i] = (int16_t)(x[i] / peak * 0.7 * 32767.0);
    return out;
}

static vector<int16_t> makeNoise(unsigned len) {
    vector<int16_t> out(len);
    uint32_t r = 12345;
    for (unsigned i = 0; i < len; i++) {
        r = r * 1664525u + 1013904223u;
        out[i] = (int16_t)((int32_t)(r >> 16) - 32768) / 2;
    }
    return out;
}

static double snrDb(const int16_t* ref, const int16_t* x, unsigned len) {
    double sig = 0, err = 0;
    for (unsigned i = 0; i < len; i++) {
        sig += (double)ref[i] * ref[i];
        double e = (double)x[i] - ref[i];
        err += e * e;
    }
    return 10.0 * log10((sig + 1) / (err + 1));
}

static int maxStep(const int16_t* x, unsigned len) {
    int m = 0;
    for (unsigned i = 1; i < len; i++)
        m = max(m, abs((int)x[i] - (int)x[i - 1]));
    return m;
}

/**
 * Runs the frame pattern through the PLC.
 * @returns The output, and the pitch estimate at the first erasure.
 */
static vector<int16_t> run(unsigned rate, const vector<int16_t>& in,
    unsigned* pitch) {
    const unsigned n = rate / 100;
    Plc* plc = new Plc();
    plc->setSampleRate(rate);
    vector<int16_t> out(FRAMES * n);
    *pitch = 0;
    for (unsigned f = 0; f < FRAMES; f++) {
        if (isLost(f)) {
            plc->badFrame(out.data() + f * n, n);
            if (f == 20)
                *pitch = plc->getPitchWavelength();
        }
        else
            plc->goodFrame(in.data() + f * n, out.data() + f * n, n);
    }
    delete plc;
    if (dumpFile)
        for (int16_t s : out)
            fprintf(dumpFile, "%d\n", s);
    return out;
}

static void testRate(unsigned rate) {
    const unsigned n = rate / 100;
    const unsigned k = rate / 8000;
    const unsigned lag = 30 * k;
    const unsigned period = rate / F0;
    const vector<int16_t> in = makeHarmonics(rate, FRAMES * n);
    unsigned pitch;
    const vector<int16_t> out = run(rate, in, &pitch);

    // The output is the input delayed by the PLC lag (3.75ms)
    vector<int16_t> ref(FRAMES * n, 0);
    for (unsigned i = lag; i < FRAMES * n; i++)
        ref[i] = in[i - lag];

    // Good audio passes through exactly, before the first loss and
    // again from the second good frame after each loss.
    for (unsigned f : { 5u, 19u, 23u, 28u, 30u })
        for (unsigned i = 0; i < n; i++)
            assert(out[f * n + i] == ref[f * n + i]);

    // The pitch is found (a multiple of the period is just as good for a
    // periodic signal)
    assert(pitch >= 40 * k && pitch <= 120 * k);
    const unsigned rem = pitch % period;
    assert(rem <= 1 || rem >= period - 1);

    // The concealment resembles what was lost
    const double snr20 = snrDb(ref.data() + 20 * n, out.data() + 20 * n, n);
    // A two frame loss, including the recovery frame
    const double snr25 = snrDb(ref.data() + 25 * n, out.data() + 25 * n, 3 * n);
    // Compared with silence, which is what we had for SLIN_48K
    vector<int16_t> zeros(n, 0);
    const double snrSilence = snrDb(ref.data() + 20 * n, zeros.data(), n);
    assert(snr20 > 15.0);
    assert(snr25 > 6.0);
    assert(snrSilence < 1.0);

    // No clicks: the biggest sample-to-sample step stays near that of the
    // real signal, through the losses and recoveries.
    const int refStep = maxStep(ref.data() + 5 * n, 26 * n);
    const int outStep = maxStep(out.data() + 5 * n, 26 * n);
    assert(outStep <= refStep * 3 / 2);

    // A long loss fades out: 20% per 10ms after the first 10ms, so it's
    // silent after 60ms.
    for (unsigned i = 0; i < n; i++)
        assert(out[(FRAMES - 1) * n + i] == 0);
    // ... but not right away
    int16_t peak32 = 0;
    for (unsigned i = 0; i < n; i++)
        peak32 = max(peak32, (int16_t)abs(out[32 * n + i]));
    assert(peak32 > 1000);

    cout << rate << " Hz: pitch " << pitch << " (period " << period
        << "), SNR 1st loss " << snr20 << " dB, 2-frame loss " << snr25
        << " dB, max step " << outStep << "/" << refStep << endl;
}

// Non-periodic audio must still be handled safely
static void testNoise(unsigned rate) {
    const unsigned n = rate / 100;
    const vector<int16_t> in = makeNoise(FRAMES * n);
    unsigned pitch;
    const vector<int16_t> out = run(rate, in, &pitch);
    assert(pitch >= 40 * (rate / 8000) && pitch <= 120 * (rate / 8000));
    for (unsigned i = 0; i < n; i++)
        assert(out[(FRAMES - 1) * n + i] == 0);
}

// Silence in, silence out
static void testSilence(unsigned rate) {
    const unsigned n = rate / 100;
    const vector<int16_t> in(FRAMES * n, 0);
    unsigned pitch;
    const vector<int16_t> out = run(rate, in, &pitch);
    for (int16_t s : out)
        assert(s == 0);
}

// Switching rates (and reset) leaves nothing behind
static void testRateChange() {
    Plc* plc = new Plc();
    plc->setSampleRate(48000);
    vector<int16_t> in = makeHarmonics(48000, 480), out(480);
    plc->goodFrame(in.data(), out.data(), 480);
    plc->badFrame(out.data(), 480);
    plc->setSampleRate(8000);
    vector<int16_t> z(80, 0), o(80);
    plc->goodFrame(z.data(), o.data(), 80);
    plc->badFrame(o.data(), 80);
    for (int16_t s : o)
        assert(s == 0);
    delete plc;
}

int main(int argc, const char** argv) {
    if (argc > 1) {
        dumpFile = fopen(argv[1], "w");
        assert(dumpFile);
    }
    for (unsigned rate : { 8000u, 16000u, 48000u }) {
        testRate(rate);
        testNoise(rate);
        testSilence(rate);
    }
    testRateChange();
    cout << "sizeof(Plc) " << sizeof(Plc) << endl;
    if (dumpFile)
        fclose(dumpFile);
    cout << "All PLC tests passed" << endl;
    return 0;
}
