#!/bin/bash
# replay of every module of the three libraries (version 3.5.0) by leanchecker, eight processes
B=<runs>/certify-ed-lean-records-20261203; O=$B/out/replay350b; mkdir -p $O; cd $B/repo/lean || exit 1
export ELAN_HOME=$B/elan PATH=$B/elan/bin:$PATH HOME=$B/home
{ echo "sources:"; sha256sum -c $O/lean350.sha --quiet && echo "the $(wc -l < $O/lean350.sha) source files are those of version 3.5.0"
echo "lake build:"; taskset -c 192-207 lake build CertifyCore CertifyMathlib CertifyApps 2>&1 | tail -2; date -u; } > $O/head.txt 2>&1
grep -q "source files are those" $O/head.txt || exit 1
cut -c67- $O/lean350.sha | sed 's#\.lean$##; s#/#.#g' > $O/modules.txt
export O; run() { s=$(date +%s); taskset -c 192-207 lake env leanchecker $1 > $O/$1.log 2>&1; echo "$1 exit $? $(( $(date +%s)-s )) s, output $(wc -c < $O/$1.log) bytes"; }; export -f run
xargs -P 8 -I{} bash -c 'run {}' < $O/modules.txt > $O/replay.txt; date -u >> $O/head.txt; echo DONE >> $O/head.txt
lake env lean Audit/AxiomAudit.lean > $O/axiom_audit.txt 2>&1
taskset -c 192-207 $B/venv_nanoda/bin/python Drafts/Counting/nanoda_counting.py --lean-bin $B/elan/toolchains/leanprover--lean4---v4.35.0/bin --work $B/nanoda_work/b --theorems $O/nan.txt --out $O/nanoda.jsonl --mem-mib 12288 > $O/nanoda.log 2>&1
echo ALLDONE >> $O/head.txt
