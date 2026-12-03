docker run --rm --name vllm -d `
    --gpus all `
    --ipc=host `
    -p 127.0.0.1:8000:8000 `
    -v huggingface:/root/.cache/huggingface `
    vllm/vllm-openai:latest `
    --model Qwen/Qwen2.5-3B-Instruct-AWQ `
    --dtype half `
    --gpu-memory-utilization 0.70 `
    --max-model-len 4096 `
    --max-num-seqs 1 `
    --enforce-eager `
    --enable-auto-tool-choice `
    --tool-call-parser hermes
