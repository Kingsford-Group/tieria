namespace Nadleeh {
    import Std.Canon.*;
    import Std.Convert.*;
    import Std.Diagnostics.*;
    import Std.Math.*;
    import Std.Measurement.*;
    import Std.StatePreparation.*;


    function CeilLog2Positive(n : Int) : Int {
        let target = if n <= 1 { 2 } else { n };
        mutable bits = 0;
        mutable current = 1;
        while current < target {
            set bits += 1;
            set current *= 2;
        }
        bits
    }

    // Returns the number of bits needed to index into an array of the given size, assuming the size is a power of two.
    // Fails if the size is not a positive power of two.
    // Input should already be padded to a power of two.
    // Classical computation.
    function ExactLog2PowerOfTwo(size : Int) : Int {
        if size <= 0 {
            fail "State vectors must have positive length.";
        }

        mutable bits = 0;
        mutable current = 1;
        while current < size {
            set bits += 1;
            set current *= 2;
        }

        if current != size {
            fail "State vectors must have a power-of-two length.";
        }

        bits
    }

    operation ApplyPhaseOnIntState(numberState : Int, register : Qubit[]) : Unit is Adj + Ctl {
        use flag = Qubit();
        within {
            X(flag);
        } apply {
            ApplyControlledOnInt(numberState, Z, register, flag);
        }
    }

    operation PhaseFlipOnAllZero(register : Qubit[]) : Unit is Adj + Ctl {
        ApplyPhaseOnIntState(0, register);
    }

    operation ApplySequenceIndexPreparation(
        sequenceStates : Double[][],
        seqIndex : Qubit[],
        data : Qubit[]
    ) : Unit is Adj + Ctl {
        // Use sequence index (seqIndex) to prepare the corresponding sequence state in the data register.
        for s in 0 .. Length(sequenceStates) - 1 {
            let prep = PreparePureStateD(sequenceStates[s], _);
            ApplyControlledOnInt(s, prep, seqIndex, data);
        }
    }

    operation ApplyUniformSequenceIndexPreparation(
        indexAmplitudes : Double[],
        indexReg : Qubit[]
    ) : Unit is Adj + Ctl {
        // Input indexAmplitudes should be uniform over the number of sequences.
        PreparePureStateD(indexAmplitudes, indexReg);
    }

    operation ApplyLessThanFlag(
        left : Qubit[],
        right : Qubit[],
        less : Qubit
    ) : Unit is Adj {
        let n = Length(left);
        if n != Length(right) {
            fail "Comparison registers must have the same width.";
        }

        use eqPrefix = Qubit[n + 1];
        within {
            // eqPrefix[k] means: all bits more significant than k are equal.
            // The input registers are little-endian, so the most significant bit is n - 1.
            X(eqPrefix[n]);

            for k in n - 1 .. -1 .. 0 {
                // Case original left[k] = 0 and right[k] = 0.
                X(left[k]);
                X(right[k]);
                Controlled X([eqPrefix[k + 1], left[k], right[k]], eqPrefix[k]);
                X(right[k]);
                X(left[k]);

                // Case original left[k] = 1 and right[k] = 1.
                Controlled X([eqPrefix[k + 1], left[k], right[k]], eqPrefix[k]);
            }
        } apply {
            for k in n - 1 .. -1 .. 0 {
                // If the more significant prefix is equal and the first differing bit
                // has left[k] = 0, right[k] = 1, then left < right.
                X(left[k]);
                Controlled X([eqPrefix[k + 1], left[k], right[k]], less);
                X(left[k]);
            }
        }
    }

    operation ApplyIndexedOverlapA(
        sequenceStates : Double[][],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        ApplySequenceIndexPreparation(sequenceStates, iReg, a);
        ApplySequenceIndexPreparation(sequenceStates, jReg, b);

        H(good);
        for idx in 0 .. Length(a) - 1 {
            Controlled SWAP([good], (a[idx], b[idx]));
        }
        H(good);

        X(good);
    }

    operation ApplyIndexedQ(
        sequenceStates : Double[][],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        within {
            X(good);
        } apply {
            Z(good);
        }

        within {
            Adjoint ApplyIndexedOverlapA(sequenceStates, iReg, jReg, good, a, b);
        } apply {
            PhaseFlipOnAllZero([good] + a + b);    
        }
    }

    operation ApplyInverseQft(eval : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(eval);

        if n > 1 {
            for idx in 0 .. (n / 2) - 1 {
                SWAP(eval[idx], eval[n - 1 - idx]);
            }
        }

        for j in 0 .. n - 1 {
            if j > 0 {
                for m in 0 .. j - 1 {
                    let denom = 1 <<< (j - m);
                    Controlled R1([eval[m]], (-PI() / IntAsDouble(denom), eval[j]));
                }
            }
            H(eval[j]);
        }
    }

    operation ApplyIndexedQaePhaseEstimation(
        sequenceStates : Double[][],
        eval : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        ApplyIndexedOverlapA(sequenceStates, iReg, jReg, good, a, b);

        for qubit in eval {
            H(qubit);
        }

        for k in 0 .. Length(eval) - 1 {
            let power = 1 <<< k;
            for _ in 1 .. power {
                Controlled ApplyIndexedQ([eval[k]], (sequenceStates, iReg, jReg, good, a, b));
            }
        }

        ApplyInverseQft(eval);
    }

    operation ApplyLegalEvalBandMarkingOracle(
        yLow : Int,
        yHigh : Int,
        iReg : Qubit[],
        jReg : Qubit[],
        eval : Qubit[]
    ) : Unit is Adj {
        // Mark the pairs (i, j) whose evaluation is in the legal band [yLow, yHigh] and i < j by applying a phase flip.
        // This is used as the oracle in the Grover search over pairs of sequences.
        if yLow < 0 or yHigh < yLow {
            fail "Invalid QAE pass band.";
        }

        use legal = Qubit();
        within {
            ApplyLessThanFlag(iReg, jReg, legal);
        } apply {
            for y in yLow .. yHigh {
                Controlled ApplyPhaseOnIntState([legal], (y, eval));
            }
        }
    }

    operation ApplyAllPairsIndexedPreparation(
        indexAmplitudes : Double[],
        sequenceStates : Double[][],
        eval : Qubit[],
        pair : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        // Prepare the ordered rectangle R = {0, ..., N - 1} x {0, ..., N - 1}
        // by two independent prefix-uniform index preparations. This replaces the
        // previous full pair-state preparation over a length-O(N^2) amplitude vector.
        ApplyUniformSequenceIndexPreparation(indexAmplitudes, iReg);
        ApplyUniformSequenceIndexPreparation(indexAmplitudes, jReg);
        ApplyIndexedQaePhaseEstimation(sequenceStates, eval, iReg, jReg, good, a, b);
    }

    operation ApplyOuterPreparedStateDiffusion(
        indexAmplitudes : Double[],
        sequenceStates : Double[][],
        eval : Qubit[],
        pair : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        within {
            Adjoint ApplyAllPairsIndexedPreparation(indexAmplitudes, sequenceStates, eval, pair, iReg, jReg, good, a, b);
        } apply {
            PhaseFlipOnAllZero(eval + pair + [good] + a + b);
        }
    }

    operation ApplyIndexedIJQaeGroverSearch(
        indexAmplitudes : Double[],
        sequenceStates : Double[][],
        yLow : Int,
        yHigh : Int,
        groverIters : Int,
        eval : Qubit[],
        pair : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit {
        // Prepare the initial state as a superposition over all (i, j) pairs, with the evaluation of each pair stored in the eval register.
        ApplyAllPairsIndexedPreparation(indexAmplitudes, sequenceStates, eval, pair, iReg, jReg, good, a, b); // Ha...

        if groverIters > 0 {
            for _ in 1 .. groverIters {
                ApplyLegalEvalBandMarkingOracle(yLow, yHigh, iReg, jReg, eval);
                ApplyOuterPreparedStateDiffusion(indexAmplitudes, sequenceStates, eval, pair, iReg, jReg, good, a, b);
            }
        }
    }

    function IndexRegisterWidth(indexAmplitudes : Double[]) : Int {
        ExactLog2PowerOfTwo(Length(indexAmplitudes))
    }

    function DataRegisterWidth(sequenceStates : Double[][]) : Int {
        ExactLog2PowerOfTwo(Length(sequenceStates[0]))
    }

    function SequenceRegisterWidth(sequenceStates : Double[][]) : Int {
        CeilLog2Positive(Length(sequenceStates))
    }

    operation MeasureIndexedIJAfterSearch(
        indexAmplitudes : Double[],
        sequenceStates : Double[][],
        evalQubits : Int,
        yLow : Int,
        yHigh : Int,
        groverIters : Int
    ) : Int {
        // Measures the final state after the Grover search and returns the observed (i, j) pair index as an integer.
        let indexBits = IndexRegisterWidth(indexAmplitudes); // resize (check)
        let seqBits = SequenceRegisterWidth(sequenceStates); // resize (padding)
        let pairBits = 2 * indexBits;
        let dataBits = DataRegisterWidth(sequenceStates); // resize (check)

        if indexBits != seqBits {
            fail "The index amplitude register width must equal ceil(log2(numSequences)).";
        }

        use eval = Qubit[evalQubits];
        use pair = Qubit[pairBits];
        use good = Qubit();
        use a = Qubit[dataBits];
        use b = Qubit[dataBits];

        // The pair register is structured as [iReg | jReg] which represents the superposition of all (i, j) pairs.
        let iReg = pair[0 .. seqBits - 1];
        let jReg = pair[seqBits .. pairBits - 1];

        ApplyIndexedIJQaeGroverSearch(
            indexAmplitudes,
            sequenceStates,
            yLow,
            yHigh,
            groverIters,
            eval,
            pair,
            iReg,
            jReg,
            good,
            a,
            b
        );
        // DumpMachine(); // Output the full quantum state for debugging.
        let stateIndex = MeasureInteger(pair);
        ResetAll(pair + eval + [good] + a + b);
        stateIndex
    }
}
