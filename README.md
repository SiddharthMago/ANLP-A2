# 1) create & activate venv (optional)
python -m venv .venv && source .venv/bin/activate

# 2) install deps
pip install -r requirements.txt

# 3) run (defaults are your notebook values)
2.1: 
```
python 2_1.py
python 2_1_eval.py
```

2.2:
```
python q2_2_ptq_int8.py

# custom
python q2_2_ptq_int8.py \
--finetuned_ckpt ./finetuned/best-model \
--dataset_name ag_news --split test \
--max_length 256 --batch_size 8 \
--output_dir ./q2_2_out
```

2.3:
```
# 8-bit load (default)
python q2_3_bnb_eval.py --finetuned_ckpt ./finetuned/best-model --load_in 8

# 4-bit load
python q2_3_bnb_eval.py --finetuned_ckpt ./finetuned/best-model --load_in 4

# more controls
python q2_3_bnb_eval.py \
  --dataset_name ag_news --split test \
  --batch_size 16 --max_length 256 \
  --output_dir ./q2_3_out
```