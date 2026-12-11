docker run --rm --name vllm -d `
    --ipc=host `
    -p 127.0.0.1:8000:8000 `
    -v huggingface:/root/.cache/huggingface `
    -e VLLM_CPU_KVCACHE_SPACE=1 `
    vllm/vllm-openai-cpu:latest-x86_64 `
    Qwen/Qwen2.5-3B-Instruct `
    --dtype bfloat16 `
    --max-model-len 4096 `
    --max-num-seqs 1 `
    --enforce-eager `
    --enable-auto-tool-choice `
    --tool-call-parser hermes