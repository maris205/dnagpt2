#!/bin/bash
# 把 studio/ 目录推到魔搭创空间。先在网页上创建空间，再跑这个。
set -euo pipefail
: "${MODELSCOPE_API_TOKEN:?请先 export MODELSCOPE_API_TOKEN=<你的写入令牌>}"

STUDIO_PATH="RflyUT/promoter-demo"          # 组织/空间名
WORK=$(mktemp -d)

git lfs install
# ⚠️ token 出现在 URL 里 → 它会被写进 .git/config。所以用临时目录，推完就删。
git clone "http://oauth2:${MODELSCOPE_API_TOKEN}@www.modelscope.cn/studios/${STUDIO_PATH}.git" "$WORK/repo"

cp app.py README.md requirements.txt packages.txt "$WORK/repo/"
cd "$WORK/repo"
git add app.py README.md requirements.txt packages.txt
git -c user.name="course-bot" -c user.email="noreply@example.com" \
    commit -m "deploy: 启动子预测 Demo（第 12 章）" || echo "没有改动，跳过提交"
git push

cd /; rm -rf "$WORK"               # ← 连带 .git/config 里的 token 一起删掉
echo "推送完成。接下来回网页点「立即发布」/「上线」。"
