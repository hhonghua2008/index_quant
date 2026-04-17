# end2end
1. usim
    python usim/usim.py -c yamls/usim/usim.yaml --log ./logs/usim.log

2. rama
    python main_rama.py sample.yaml --log-level DEBUG
    python main_rama.py dump.yaml --runner DumpRunner

3. atom
    # Recommended: Use subcommand mode (unified CLI interface)
    train:
        python main_atom.py train -c yamls/atom/h_test.yaml --runner Simple
    
    predict:
        python main_atom.py predict -c yamls/atom/h_pred.yaml --runner Simple
    
    eval:
        python main_atom.py eval -c yamls/atom/h_test.yaml --runner Simple
    
    export:
        python main_atom.py export -c yamls/atom/h_test.yaml --format=onnx --experiment-id=h_test
    
    # Alternative: Traditional mode (backward compatible, auto-detects Local mode)
    train:
        python main_atom.py -c yamls/atom/h_test.yaml --experiment-id=h_test --cluster=Local --runner=General
    
    predict:
        python main_atom.py -c yamls/atom/h_pred.yaml --mode=predict --experiment-id=h_pred \
            --pred-save-path=output/predictions/h_pred.npy --cluster=Local --runner=General
    
    # Legacy: Shell script wrapper (still supported)
    train:
        sh -x script/local-run.sh -c yamls/atom/h_test.yaml --experiment-id=h_test
    
    predict:
        sh -x script/local-run.sh -c yamls/atom/h_pred.yaml --mode=predict \
            --pred-save-path=output/predictions/h_pred.npy --experiment-id=h_pred

4. hold searcher:
    python  searcher/hold_searcher.py -m train -c yamls/searcher/test.yaml

5. python main_sig2hold.py -c yamls/sig2hold/sig2hold.yaml --debug

note:
1. pct_chg = close / close_prev * 100
2. close_ret = pct_chg / 100

python pipeline/pipeline.py -c yamls/pipeline/pipeline_linux.yaml --start_date=20100101 --end_date=20250109

# index_quant
