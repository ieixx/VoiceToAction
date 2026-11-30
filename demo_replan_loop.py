import sys

from replan_loop import run_mock_replan_loop, run_streaming_replan_loop


if __name__ == "__main__":
    use_stream = "--stream" in sys.argv
    if use_stream:
        result = run_streaming_replan_loop("去客厅的桌子上拿苹果")
    else:
        result = run_mock_replan_loop("去客厅的桌子上拿苹果")

    if not use_stream:
        if result.success:
            print("[done] 非流式对照完成：已成功达到目标", flush=True)
        else:
            print(f"[done] 非流式对照结束：{result.terminated_reason}", flush=True)
