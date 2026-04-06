# 使用方法


任意のpython環境にrequirements.txtのパッケージをインストールいただき、以下のコマンドを実行すると画面が立ち上がります。

```bash
python ./scripts/realtime.py --video_path ./my_drec_data/NORMAL/Front/20260331_155722_F_Nor.AVI --det_model models/best.onnx --infer_mode crop --output_mode display --use_cuda

```

## 各引数の説明
- video_path
    入力する動画ファイルの指定

- det_model
    使用する物体検知モデルのファイルパス

- infer_mode
    crop もしくは resize_only
    crop: 検知精度向上のため真ん中3箇所＋オリジナルの4枚の検知結果を合成するモード
    resize_only: オリジナルの1枚のみを使って推論

- output_mode
    display もしくは save
    displayであれば画面での表示のみ
    saveモードであれば、--output_video にて指定したファイルに描画した動画ファイルを保存

- use_cuda
    フラグ使用時は、GPUを使用した推論を実行する。ただし、GPUが存在しない、もしくはonnxの"CUDAExecutionProvider"を使用できない場合には、CPUでの推論に移行する。
 

# Docker環境を使用する場合
```bash
cd docker
docker compose up -d --build
```

にて当環境用のコンテナ作成ができます。
ただし、ディスプレイ等の環境変数は適宜変更が必要かもしれません。

