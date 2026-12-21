# 会议摘要人工盲评

在服务器项目根目录执行 `python mannul/prepare.py --output mannul-batch`。默认在 test_result/ami100_task_queue 查找最近一份至少有50个完整配对的四方评估。如果需指定批次，追加 `--evaluation <含 evaluation_manifest.json 和 summary.json 的评估目录>`。在原服务器运行，以便读取 manifest 中的绝对路径。每个新批次使用新的输出目录。

按评估报告 paired_ids 的原顺序取前50个完整配对，核对 ID、参考答案与会议原文，读取 semantic 和 direct_text 摘要。25份将工作流放在A侧，其余放在B侧，顺序随机。只向审核者分发 review.json，研究者单独保存 private-key.json。

本机进入 mannul，执行 `npm ci` 和 `npm run dev`。打开终端打印的网址并选择 review.json。两份摘要都按要点覆盖、信息一致、表达清晰、简洁去重打1–5分，之后选择 A、B 或平局。每次点击均以带时间戳的事件保存在当前浏览器。刷新后重新导入相同 review.json 恢复进度。每位审核者使用独立浏览器配置并分别导出记录。

右上角按每个样本最新偏好计数。右下角导入评分记录后，统计该文件内已完成投票样本的偏好次数与双方各项平均分，不覆盖当前评分。研究者可再导入私有映射，计算真实方法的得票与均分并导出统计。样本参考答案支持对一致性与覆盖的比较，不能核实原会议中参考答案以外的事实。
