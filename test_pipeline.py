#!/usr/bin/env python3
import json
import urllib.request
import sys

def test_pipeline():
    # Step 1: Load demo data
    print("Step 1: Loading demo data...")
    req = urllib.request.Request('http://localhost:8000/api/demo', method='GET')
    try:
        resp = urllib.request.urlopen(req, timeout=30)
        data = json.loads(resp.read().decode())
        print(f"✓ Demo loaded: {data['message']}")
        print(f"  Dataset: {data['summary']['n_rows']} rows, {data['summary']['n_snp_features']} SNP features")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

    # Step 2: Preprocess
    print("\nStep 2: Preprocessing...")
    preprocess_body = {
        "variance_threshold": 0.01,
        "test_size": 0.20
    }
    req = urllib.request.Request(
        'http://localhost:8000/api/preprocess',
        data=json.dumps(preprocess_body).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    try:
        resp = urllib.request.urlopen(req, timeout=60)
        data = json.loads(resp.read().decode())
        print(f"✓ Preprocessing complete")
        print(f"  Features: {data['n_features']}, Train: {data['train_size']}, Test: {data['test_size']}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

    # Step 3: Train
    print("\nStep 3: Training models (this may take a while)...")
    train_body = {
        "models": ["Logistic Regression", "Random Forest"],
        "run_cv": False
    }
    req = urllib.request.Request(
        'http://localhost:8000/api/train',
        data=json.dumps(train_body).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    try:
        resp = urllib.request.urlopen(req, timeout=300)
        data = json.loads(resp.read().decode())
        print(f"✓ Training complete")
        print(f"  Best model: {data.get('_best_model')}")
        for model in train_body['models']:
            if model in data:
                metrics = data[model]['metrics']
                print(f"  {model}: AUC={metrics['roc_auc']}, F1={metrics['f1']}")
        return True
    except urllib.error.HTTPError as e:
        print(f"✗ HTTP Error {e.code}: {e.read().decode()}")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_pipeline()
    sys.exit(0 if success else 1)
