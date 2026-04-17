#!/bin/bash
# GPU 监控脚本
# 使用方法: ./rama/monitor_gpu.sh

echo "开始监控 GPU 使用情况..."
echo "按 Ctrl+C 停止监控"
echo ""

# 使用 iostat 监控（如果可用）
if command -v iostat &> /dev/null; then
    iostat -w 1 -c 2
else
    echo "iostat 不可用，使用 powermetrics（需要 sudo）"
    echo ""
    echo "如果需要更详细的 GPU 信息，可以运行："
    echo "  sudo powermetrics --samplers gpu_power -i 1000"
    echo ""
    echo "或者使用 Activity Monitor 的 GPU History 窗口"
fi
