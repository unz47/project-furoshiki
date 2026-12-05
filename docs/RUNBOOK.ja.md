# 実行手順書（RUNBOOK）

Amazon Ergo 1.0 を日本語向けに圧縮し、RAM 約200GBで動かすまでの手順です。
各フェーズはそれ単体で公開できる成果物が出るように区切っています。

> この手順で使うツールは、llama.cpp `4066b9d`（2026-12-05）で動作確認済みです。
> 毎週の e2e CI（`.github/workflows/e2e.yml`）が最新の llama.cpp で同じパイプラインを回しています。

## 全体像

| フェーズ | 目的 | 環境 | 先に進む条件 |
|---|---|---|---|
| 0 | 原本の日本語力を測る | 手元PC＋Bedrock | 原本の日本語が実用レベル |
| 1 | 日本語がどのエキスパートを通るか測る | 大容量RAMマシン（約700GB）またはGPUノード | 統計と基準logitsがそろう |
| 2 | 剪定なしの日本語校正量子化 | 同上 | 英語校正版よりja KLが明確に低い |
| 3 | 200GB版 | 同上 | 品質ゲート通過 |
| 4 | 実行環境の最適化 | 手元PC | ー |

## 共通の準備

```bash
git clone https://github.com/unz47/project-furoshiki && cd project-furoshiki
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,calib]"
pytest -q

# llama.cpp と furoshiki-route-dump（フェーズ1以降）
git clone --depth 1 https://github.com/ggml-org/llama.cpp ../llama.cpp
tools/route-dump/build.sh ../llama.cpp -DLLAMA_CURL=OFF        # GPUがあれば -DGGML_CUDA=ON を追加
pip install -e ../llama.cpp/gguf-py
export LLAMA=../llama.cpp/build/bin

# 動作確認：小さなErgoでパイプライン全体を通す
FUROSHIKI_LLAMA_BIN=$LLAMA pytest -q tests/test_e2e_llamacpp.py
```

**鍵の扱い**：APIキーは `read -s VAR && export VAR` で入れる（シェル履歴に残さない）。`runs/`・`data/`・`.env*` はgit対象外。

---

## フェーズ0：原本の日本語ベースライン

1. **Bedrock APIキー**：コンソール → Amazon Bedrock → API keys。短期キー推奨。403が出たら Model access を確認。
   Ergoは東京リージョンでは Global cross-Region inference のみ（プロファイルは設定済み）。
2. **スモーク（22問）**
   ```bash
   read -s AWS_BEARER_TOKEN_BEDROCK && export AWS_BEARER_TOKEN_BEDROCK
   furoshiki smoke --profile bedrock-ergo --limit 3 --out runs/bedrock/try.json
   furoshiki smoke --profile bedrock-ergo --out runs/bedrock/smoke.json
   ```
   FAILは `text` を目視。判定が厳しすぎる場合は `furoshiki/eval/data/ja_smoke.yaml` を直す。
3. **JMMLU**（配布元から取得、ライセンス確認、データはコミットしない）
   ```bash
   furoshiki jmmlu data/jmmlu-csv --out data/jmmlu.jsonl     # 列配置は最初の1件の表示で確認
   furoshiki mcq --profile bedrock-ergo --data data/jmmlu.jsonl --limit 300 --out runs/bedrock/jmmlu.json
   ```
4. **判断**：スモーク18/22以上かつ回答が自然 → フェーズ1へ。弱ければ結果を公開しベースモデルを再検討。
5. `reports/ergo-1.0-ja-baseline.md` に数字・コマンド・日付を書いてコミット。

---

## フェーズ1：ルーティング統計と基準logits

**マシン**：公式GGUF（MXFP4、約622GB）が載るもの。CPUのみなら RAM 768GB級（例：EC2 メモリ最適化インスタンス）、
GPUがあれば `-ngl` で一部をGPUへ。ディスクは2TB程度。**使い終わったら必ず停止。**

1. **校正・評価テキスト**（評価用はホールドアウトで校正に使わない）
   ```bash
   furoshiki calib furoshiki/calib/mix-ja-default.yaml --out-dir data/calib-v1
   ```
   コードはライセンスが明確なOSSを `data/code/` に。Ergo自身にBedrockで日本語のコーディング対話・ツール呼び出しを
   書かせたデータを混ぜると、実際の使われ方に近づく。
2. **ルーティングを記録**（ドメインごとに）
   ```bash
   $LLAMA/furoshiki-route-dump -m ergo-mxfp4.gguf -c 4096 -t $(nproc) --with-norms \
     --domain ja=data/calib-v1/calib-ja.txt --domain code=data/calib-v1/calib-code.txt \
     --domain en=data/calib-v1/calib-en.txt --max-tokens 500000 --out runs/routes-v1.frst
   furoshiki stats-import runs/routes-v1.frst --out runs/stats-v1.npz
   ```
   `stats-import` がドメイン間のルーティング重なり度を表示する。**これが最初の独自知見**（層別の図にしてレポート化）。
   複数マシンで分割した場合は `stats-import a.frst b.frst ...` でマージ。
3. **基準logits**（ドメイン別、各数万トークンに絞る：語彙26万なので .kld は大きい）
   ```bash
   for d in ja code en; do
     $LLAMA/llama-perplexity -m ergo-mxfp4.gguf -f data/calib-v1/eval-$d.txt -c 4096 --kl-divergence-base runs/base-$d.kld
   done
   ```

---

## フェーズ2：剪定なしの日本語校正量子化（中心的な主張の実証）

```bash
$LLAMA/llama-imatrix -m ergo-mxfp4.gguf -f data/calib-v1/calib-all.txt -o runs/imatrix-ja.gguf
$LLAMA/llama-imatrix -m ergo-mxfp4.gguf -f data/calib-v1/calib-en.txt  -o runs/imatrix-en.gguf

furoshiki quant-args recipes/ergo/furoshiki-ja-hc.yaml --src ergo-bf16.gguf --dst runs/hc-ja.gguf \
  --imatrix runs/imatrix-ja.gguf --types-out runs/types-hc.txt --bin $LLAMA/llama-quantize | sh
furoshiki quant-args recipes/ergo/furoshiki-ja-hc.yaml --src ergo-bf16.gguf --dst runs/hc-en.gguf \
  --imatrix runs/imatrix-en.gguf --types-out runs/types-hc.txt --bin $LLAMA/llama-quantize | sh

for m in hc-ja hc-en; do for d in ja code en; do
  furoshiki kld --bin $LLAMA/llama-perplexity --model runs/$m.gguf --text data/calib-v1/eval-$d.txt \
    --base-logits runs/base-$d.kld -- -c 4096
done; done
```
入力GGUFは高精度のもの（BF16を `convert_hf_to_gguf.py` で変換、またはMXFP4 GGUF）。
**判断**：ja版の日本語KLが明確に低く、code/enはほぼ同等なら成功。この比較表を公開。

---

## フェーズ3：200GB版

**経路の選択**
- **標準llama.cppで動かす（推奨の初手）**：全層同数。`furoshiki-ja-s-uniform`（142/層、180GB）／`-m-uniform`（168/層、210GB）
- **端の層を守る非一様版**：`furoshiki-ja-s` ／ `-m`。層ごとのエキスパート数に対応したローダーが必要（llama.cpp側の対応待ち）

```bash
# 計画（標準llama.cpp向け）
furoshiki plan runs/stats-v1.npz --total 8946 --uniform --criterion mass --out plans/ja-s-u-v1.json
# 出力の「routing mass kept」で ja / code / en がどれだけ残ったか確認。重みや --protect-top-frac を調整

# GGUFを剪定 → imatrix → 量子化
furoshiki prune-gguf ergo-bf16.gguf runs/pruned-s-u.gguf --plan plans/ja-s-u-v1.json
$LLAMA/llama-imatrix -m runs/pruned-s-u.gguf -f data/calib-v1/calib-all.txt -o runs/imatrix-s-u.gguf
furoshiki quant-args recipes/ergo/furoshiki-ja-s-uniform.yaml --src runs/pruned-s-u.gguf \
  --dst runs/furoshiki-ja-s-u.gguf --imatrix runs/imatrix-s-u.gguf --types-out runs/types-s-u.txt \
  --bin $LLAMA/llama-quantize | sh

# 品質ゲート（ドメイン別）
for d in ja code en; do
  furoshiki kld --bin $LLAMA/llama-perplexity --model runs/furoshiki-ja-s-u.gguf \
    --text data/calib-v1/eval-$d.txt --base-logits runs/base-$d.kld -- -c 4096
done
```

safetensorsで剪定する場合（非一様版や、HF形式で配る場合）は `furoshiki prune <src_dir> <dst_dir> --plan ...`。
MXFP4のブロック・スケール、BF16、FP32ルーターを正しく切り出し、`config.json` に層別のエキスパート数と残したIDを記録する。

**品質ゲート**（リリース前に必ず通す。通らなければ出さない）
- ja / code / en それぞれの KL 平均と top-1 一致率が、事前に決めた閾値以内
- 日本語スモークとJMMLUの低下が原本比で一定以内
- llama-server で `furoshiki smoke --profile local-llamacpp` を実行し、原本との差分を `furoshiki compare` で確認

**リリース**：Hugging Faceに公開。Amazon Ergo Open-Weights License とAUPを同梱し、
モデルカードにドメイン別のKL・一致率表、使った計画・レシピ・コマンドを載せる。

---

## フェーズ4：実行環境

- 実機（RAM 192〜256GB）で tok/s を測り `furoshiki budget --bandwidth` の理論上限と比較
- 非エキスパート重み（約18GB/トークン読み出し）をGPUへ：`-ot` / `--override-tensor` でエキスパート以外をGPUに
- `furoshiki-ja-hc`：フェーズ1の頻度から常駐させるエキスパート集合を選ぶ（llama.cpp の MoE キャッシュ併用）
