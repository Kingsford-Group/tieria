namespace Nadleeh {
    import Std.Canon.*;
    import Std.Convert.*;
    import Std.Diagnostics.*;
    import Std.Math.*;
    import Std.Measurement.*;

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

    function BitAtFromMsb(value : Int, posFromMsb : Int, width : Int) : Int {
        if width <= 0 {
            return 0;
        }
        let divisor = 1 <<< (width - 1 - posFromMsb);
        return (value / divisor) % 2;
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

    operation ApplyHadamards(register : Qubit[]) : Unit is Adj + Ctl {
        for q in register {
            H(q);
        }
    }

    operation ApplyUniformPrefixIndexPreparation(
        numItems : Int,
        indexReg : Qubit[]
    ) : Unit is Adj + Ctl {
        let width = Length(indexReg);
        if width == 0 {
            if numItems != 1 {
                fail "A zero-qubit prefix register can represent only one item.";
            }
        } else {
            let capacity = 1 <<< width;
            if numItems <= 0 or numItems > capacity {
                fail "Invalid prefix-uniform state size for the given register width.";
            }

            if numItems == capacity {
                ApplyHadamards(indexReg);
            } elif width == 1 {
                // numItems must be 1 here, so the desired state is |0>.
                let _noOp = numItems;
            } else {
                let half = 1 <<< (width - 1);
                let lower = indexReg[0 .. width - 2];
                let msb = indexReg[width - 1];

                if numItems <= half {
                    ApplyUniformPrefixIndexPreparation(numItems, lower);
                } else {
                    let rightCount = numItems - half;
                    let probRight = IntAsDouble(rightCount) / IntAsDouble(numItems);
                    let theta = 2.0 * ArcSin(Sqrt(probRight));

                    Ry(theta, msb);

                    // On the left branch, all lower-bits states are valid, so
                    // Hadamards prepare a full uniform state over the lower register.
                    within {
                        X(msb);
                    } apply {
                        Controlled ApplyHadamards([msb], lower);
                    }

                    // On the right branch, only the first rightCount lower states
                    // are valid, so recurse on the lower register.
                    Controlled ApplyUniformPrefixIndexPreparation([msb], (rightCount, lower));
                }
            }
        }
    }

    operation ApplyRyControlledOnPrefix(
        prefix : Int,
        prefixLen : Int,
        targetBitFromMsb : Int,
        theta : Double,
        data : Qubit[]
    ) : Unit is Adj + Ctl {
        let n = Length(data);
        let target = data[n - 1 - targetBitFromMsb];

        within {
            if prefixLen > 0 {
                for pos in 0 .. prefixLen - 1 {
                    let bit = BitAtFromMsb(prefix, pos, prefixLen);
                    if bit == 0 {
                        X(data[n - 1 - pos]);
                    }
                }
            }
        } apply {
            if prefixLen == 0 {
                Ry(theta, target);
            } else {
                Controlled Ry(data[n - prefixLen .. n - 1], (theta, target));
            }
        }
    }

    operation PrepareSparseStateFromSchedule(
        prefixLens : Int[],
        prefixes : Int[],
        targetBitsFromMsb : Int[],
        angles : Double[],
        data : Qubit[]
    ) : Unit is Adj + Ctl {
        if Length(prefixLens) != Length(prefixes) or
           Length(prefixLens) != Length(targetBitsFromMsb) or
           Length(prefixLens) != Length(angles) {
            fail "Sparse preparation schedule arrays must have the same length.";
        }

        for r in 0 .. Length(angles) - 1 {
            ApplyRyControlledOnPrefix(
                prefixes[r],
                prefixLens[r],
                targetBitsFromMsb[r],
                angles[r],
                data
            );
        }
    }

    operation ApplySparseSequenceIndexPreparation(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        seqIndex : Qubit[],
        data : Qubit[]
    ) : Unit is Adj + Ctl {
        for s in 0 .. Length(anglesAll) - 1 {
            let prep = PrepareSparseStateFromSchedule(
                prefixLensAll[s],
                prefixesAll[s],
                targetBitsAll[s],
                anglesAll[s],
                _
            );
            ApplyControlledOnInt(s, prep, seqIndex, data);
        }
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
            X(eqPrefix[n]);

            for k in n - 1 .. -1 .. 0 {
                X(left[k]);
                X(right[k]);
                Controlled X([eqPrefix[k + 1], left[k], right[k]], eqPrefix[k]);
                X(right[k]);
                X(left[k]);

                Controlled X([eqPrefix[k + 1], left[k], right[k]], eqPrefix[k]);
            }
        } apply {
            for k in n - 1 .. -1 .. 0 {
                X(left[k]);
                Controlled X([eqPrefix[k + 1], left[k], right[k]], less);
                X(left[k]);
            }
        }
    }

    operation ApplyIndexedOverlapA(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        ApplySparseSequenceIndexPreparation(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, iReg, a);
        ApplySparseSequenceIndexPreparation(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, jReg, b);

        H(good);
        for idx in 0 .. Length(a) - 1 {
            Controlled SWAP([good], (a[idx], b[idx]));
        }
        H(good);

        X(good);
    }

    operation ApplyIndexedQ(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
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

        Adjoint ApplyIndexedOverlapA(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, iReg, jReg, good, a, b);
        PhaseFlipOnAllZero([good] + a + b);
        ApplyIndexedOverlapA(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, iReg, jReg, good, a, b);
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
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        eval : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        ApplyIndexedOverlapA(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, iReg, jReg, good, a, b);

        for qubit in eval {
            H(qubit);
        }

        for k in 0 .. Length(eval) - 1 {
            let power = 1 <<< k;
            for _ in 1 .. power {
                Controlled ApplyIndexedQ([eval[k]], (prefixLensAll, prefixesAll, targetBitsAll, anglesAll, iReg, jReg, good, a, b));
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
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        eval : Qubit[],
        pair : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        let numSequences = Length(anglesAll);
        ApplyUniformPrefixIndexPreparation(numSequences, iReg);
        ApplyUniformPrefixIndexPreparation(numSequences, jReg);
        ApplyIndexedQaePhaseEstimation(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, eval, iReg, jReg, good, a, b);
    }

    operation ApplyOuterPreparedStateDiffusion(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        eval : Qubit[],
        pair : Qubit[],
        iReg : Qubit[],
        jReg : Qubit[],
        good : Qubit,
        a : Qubit[],
        b : Qubit[]
    ) : Unit is Adj + Ctl {
        within {
            Adjoint ApplyAllPairsIndexedPreparation(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, eval, pair, iReg, jReg, good, a, b);
        } apply {
            PhaseFlipOnAllZero(eval + pair + [good] + a + b);
        }
    }

    operation ApplyIndexedIJQaeGroverSearch(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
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
        ApplyAllPairsIndexedPreparation(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, eval, pair, iReg, jReg, good, a, b);

        if groverIters > 0 {
            for _ in 1 .. groverIters {
                ApplyLegalEvalBandMarkingOracle(yLow, yHigh, iReg, jReg, eval);
                ApplyOuterPreparedStateDiffusion(prefixLensAll, prefixesAll, targetBitsAll, anglesAll, eval, pair, iReg, jReg, good, a, b);
            }
        }
    }


    function SequenceRegisterWidth(anglesAll : Double[][]) : Int {
        CeilLog2Positive(Length(anglesAll))
    }

    operation PrepareIndexedIJSearchState(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        dataQubits : Int,
        evalQubits : Int,
        yLow : Int,
        yHigh : Int,
        groverIters : Int
    ) : Unit {
        let seqBits = SequenceRegisterWidth(anglesAll);
        let pairBits = 2 * seqBits;

        use eval = Qubit[evalQubits];
        use pair = Qubit[pairBits];
        use good = Qubit();
        use a = Qubit[dataQubits];
        use b = Qubit[dataQubits];

        let iReg = pair[0 .. seqBits - 1];
        let jReg = pair[seqBits .. pairBits - 1];

        ApplyIndexedIJQaeGroverSearch(
            prefixLensAll,
            prefixesAll,
            targetBitsAll,
            anglesAll,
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

        ResetAll(eval + pair + [good] + a + b);
    }

    operation DumpIndexedIJSearchState(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        dataQubits : Int,
        evalQubits : Int,
        yLow : Int,
        yHigh : Int,
        groverIters : Int
    ) : Unit {
        let seqBits = SequenceRegisterWidth(anglesAll);
        let pairBits = 2 * seqBits;

        use eval = Qubit[evalQubits];
        use pair = Qubit[pairBits];
        use good = Qubit();
        use a = Qubit[dataQubits];
        use b = Qubit[dataQubits];

        let iReg = pair[0 .. seqBits - 1];
        let jReg = pair[seqBits .. pairBits - 1];

        ApplyIndexedIJQaeGroverSearch(
            prefixLensAll,
            prefixesAll,
            targetBitsAll,
            anglesAll,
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

        DumpMachine();
        ResetAll(eval + pair + [good] + a + b);
    }

    operation MeasureIndexedIJAfterSearch(
        prefixLensAll : Int[][],
        prefixesAll : Int[][],
        targetBitsAll : Int[][],
        anglesAll : Double[][],
        dataQubits : Int,
        evalQubits : Int,
        yLow : Int,
        yHigh : Int,
        groverIters : Int
    ) : Int {
        let seqBits = SequenceRegisterWidth(anglesAll);
        let pairBits = 2 * seqBits;

        use eval = Qubit[evalQubits];
        use pair = Qubit[pairBits];
        use good = Qubit();
        use a = Qubit[dataQubits];
        use b = Qubit[dataQubits];

        let iReg = pair[0 .. seqBits - 1];
        let jReg = pair[seqBits .. pairBits - 1];

        ApplyIndexedIJQaeGroverSearch(
            prefixLensAll,
            prefixesAll,
            targetBitsAll,
            anglesAll,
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

        let stateIndex = MeasureInteger(pair);
        ResetAll(pair + eval + [good] + a + b);
        stateIndex
    }
}
