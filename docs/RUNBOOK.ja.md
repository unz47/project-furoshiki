# 実行手順書（RUNBOOK）

**目的**：Amazon Ergo 1.0 を、**コーディングエージェントとして使える範囲でできるだけ小さく**する。
サイズを先に決めず、「エージェント評価に合格する最小のモデル」を探索して見つける。

> ツールは llama.cpp `4066b9d`（2026-12-05）で動作確認済み。毎週の e2e CI が最新の llama.cpp で同じパイプラインを回しています。

## 全体の流れ

```
0. 原本の実力を測る（Bedrock）            → 合格ラインを決める
1. 校正データ = 原本にエージェント作業をさせたログ
2. ルーティング統計（どのエキスパートがエージェント作業で働くか）
3. サイズのラダー（200GB → 55GB）を二分探索
     各段: 剪定 → imatrix → 量子化 → KLで足切り → エージェント評価
4. 合格した最小の段を公開
```

## 共通の準備

```bash
git clone https://github.com/unz47/project-furoshiki && cd project-furoshiki
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,calib,agent]"

git clone --depth 1 https://github.com/ggml-org/llama.cpp ../llama.cpp
tools/route-dump/build.sh ../llama.cpp -DLLAMA_CURL=OFF          # GPUがあれば -DGGML_CUDA=ON を追加
pip install -e ../llama.cpp/gguf-py
export LLAMA=../llama.cpp/build/bin
FUROSHIKI_LLAMA_BIN=$LLAMA pytest -q                              # e2e 含めて全部通ることを確認
```

**鍵**：`read -s AWS_BEARER_TOKEN_BEDROCK && export AWS_BEARER_TOKEN_BEDROCK`（履歴に残さない）。`runs/` `data/` `.env*` はgit対象外。
**エージェント評価はモデルが書いたコードを実行します**。自分のマシンでも、コンテナかVMの中で回すのが安全です。

---

## 0. 原本の実力と合格ライン（手元PC＋Bedrock、数百円〜）

```bash
furoshiki agent --profile bedrock-ergo --repeats 3 --out runs/bedrock/agent.json   # 12タスク×3回
furoshiki smoke --profile bedrock-ergo --out runs/bedrock/smoke.json                # 日本語の基本チェック
```

`agent.json` の `success_rate` を **S0** とする。**合格ライン（例）**：
- エージェント成功率 ≥ 0.9 × S0（12タスク×3回なので、差が2〜3タスク程度は誤差）
- ツールエラー率（壊れたJSON・未知ツール） ≤ 2%
- 日本語スモークが原本から2問以上落ちない

原本自体の成功率が低い場合は、タスクが難しすぎるか、原本がこの用途に向いていません。結果を記録して判断します。

## 1. 校正データ：原本自身のエージェント作業ログ

```bash
# 原本に課題を作らせる（テストで自動検証、不合格は捨てる）
furoshiki agent-tasks-gen --profile bedrock-ergo --n 300 --out data/agent-tasks.jsonl
# 原本に解かせて対話ログを保存（成功したものだけ校正に使う）
furoshiki agent --profile bedrock-ergo --tasks data/agent-tasks.jsonl --traces data/agent-traces.jsonl \
  --out runs/bedrock/agent-train.json
# 公式GGUFのチャットテンプレートで、推論時と同じトークン列に整形
# （対話単位で1割を評価用に取り分け、校正には使わない）
furoshiki render-traces data/agent-traces.jsonl --gguf ergo-mxfp4.gguf --out data/calib-v1/calib-agent.txt \
  --eval-out data/calib-v1/eval-agent.txt
# 日本語・コード・英語の一般テキストも少し混ぜる（評価用ホールドアウトも作られる）
furoshiki calib furoshiki/calib/mix-ja-default.yaml --out-dir data/calib-v1
```

組み込みの12タスク（`eval/data/agent_tasks.yaml`）は**合否判定専用**なので、校正には絶対に混ぜない。

## 2. ルーティング統計と基準logits（大容量マシン）

**マシン**：公式GGUF（MXFP4、約622GB）が載るもの。CPUならRAM 768GB級、GPUがあれば `-ngl` で一部を載せる。**使い終わったら停止。**

```bash
$LLAMA/furoshiki-route-dump -m ergo-mxfp4.gguf -c 8192 -t $(nproc) --with-norms --max-tokens 1000000 \
  --domain agent=data/calib-v1/calib-agent.txt --domain ja=data/calib-v1/calib-ja.txt \
  --domain code=data/calib-v1/calib-code.txt --domain en=data/calib-v1/calib-en.txt \
  --out runs/routes-v1.frst
furoshiki stats-import runs/routes-v1.frst --out runs/stats-v1.npz       # ドメイン間の重なりも表示

# 足切り用の基準logits（取り分けた eval-agent.txt で。語彙26万なので数万トークンに絞る）
$LLAMA/llama-perplexity -m ergo-mxfp4.gguf -f data/calib-v1/eval-agent.txt -c 8192 --kl-divergence-base runs/base-agent.kld
```

## 3. 最小サイズの探索

### ラダーを作る

```bash
furoshiki fit --ladder "200,180,164,150,137,125,113,100,90,80,70,64,56" --out-dir recipes/ergo/ladder
```

削る順序は「エキスパート剪定50%まで → upを1.75bit → 非エキスパート縮小 → 全面1.75bit → 1.5bit台」。
各段のレシピは全層同数なので、標準のllama.cppで動く。

### 1段の作り方（例：`agent-113gb.yaml`、90エキスパート/層）

```bash
K=90; R=recipes/ergo/ladder/agent-113gb.yaml
furoshiki plan runs/stats-v1.npz --uniform --total $((K*63)) --criterion mass --min-keep 8 \
  --out plans/agent-$K.json                         # 重みの既定値は agent=0.6, ja=0.2, code=0.1, en=0.1
furoshiki prune-gguf ergo-bf16.gguf runs/pruned-$K.gguf --plan plans/agent-$K.json
$LLAMA/llama-imatrix -m runs/pruned-$K.gguf -f data/calib-v1/calib-agent.txt -o runs/imatrix-$K.gguf
furoshiki quant-args $R --src runs/pruned-$K.gguf --dst runs/agent-$K.gguf \
  --imatrix runs/imatrix-$K.gguf --types-out runs/types-$K.txt --bin $LLAMA/llama-quantize | sh
```

- 剪定は高精度のGGUF（BF16）から行うのが品質的に有利。容量が厳しければ公式MXFP4 GGUFから剪定し、
  `llama-quantize --allow-requantize` で量子化し直す（少し劣化する）。
- imatrixは剪定後のモデルで取り直す（エキスパート番号が変わるため）。
- `--criterion reap` と `mass` は、上位の段で一度だけ両方作ってKLで比べ、良いほうを以降で使う。

### 判定（安い順）

```bash
# 1) KLで足切り（数分）
furoshiki kld --bin $LLAMA/llama-perplexity --model runs/agent-$K.gguf --text data/calib-v1/eval-agent.txt \
  --base-logits runs/base-agent.kld -- -c 8192
# 2) エージェント評価（llama-server はツール呼び出しに --jinja が必要）
$LLAMA/llama-server -m runs/agent-$K.gguf --jinja -c 32768 --port 8080 &
furoshiki agent --profile local-llamacpp --repeats 3 --out runs/agent-$K/agent.json
furoshiki smoke --profile local-llamacpp --out runs/agent-$K/smoke.json
```

### 二分探索

13段なら最大4回のビルドで境界が見つかる。

1. 真ん中（例：113GB）を作って判定
2. 合格 → 小さい側の真ん中へ／不合格 → 大きい側の真ん中へ
3. 境界が見つかったら、その段の **criterion・ドメイン重み・`--protect-top-frac`** を振って、もう一段小さくできないか試す

**よくある壊れ方**（評価の内訳で見分ける）
- `bad_json` が増える → ツール呼び出し形式が崩壊。agentドメインの重みを上げる、端の層の精度を上げる
- `no_tool_replies` が増える → 指示追従が崩壊。shared expert / attention の精度を戻す
- 成功率だけ落ちる → 推論力の低下。剪定を緩め、量子化を強める（またはその逆）を比較

## 4. 公開

合格した最小の段をHugging Faceへ。Amazon Ergo Open-Weights License とAUPを同梱し、モデルカードに次を載せる：
エージェント成功率（原本との比較、試行回数つき）、ツールエラー率、ドメイン別KL、使った計画・レシピ・コマンド。

## 実行環境のメモ

- **GPUはほぼ必須**：エージェントは毎回長い文脈を読むので、CPUだけではプロンプト読み込みが極端に遅い
- `llama-server` のプロンプトキャッシュを有効に（同じ文脈の再読み込みを避ける）
- 非エキスパート重み（約18GB/トークン）をGPUへ：`-ot` / `--override-tensor` でエキスパート以外をGPUに
