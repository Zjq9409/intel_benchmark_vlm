#!/usr/bin/env python3
"""Export blog_repro results to Excel.

Usage: python3 export_excel.py OUT.xlsx LABEL=RESULT_DIR [LABEL=RESULT_DIR ...]
Example: python3 export_excel.py benchmark_raw_data.xlsx \
    4090D=blog_repro/20261207_091102_Qwen3.5-9B_tp1_4090D 5090=blog_repro/20261208_094704_Qwen3.5-9B_tp1_5090
Launch settings come from each GPU-count subdirectory's startup.log / run_info.json; blank if missing.
"""
import glob
import json
import os
import re
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BACKEND = {'opencv': 'OpenCV', 'pynvvideocodec': 'PyNvVideoCodec'}
PALETTE = ['DDEBF7', 'E2EFDA', 'FFF2CC', 'FCE4D6', 'EDEDED']
NA = '不适用'


def launch_settings(sub, backend):
    """Parse the launch script of one backend from startup.log."""
    path = os.path.join(sub, 'startup.log') if sub else ''
    if not path or not os.path.isfile(path):
        return {}
    text = open(path, encoding='utf-8', errors='replace').read()
    parts = re.split(r'===== (\w+) server startup =====', text)
    section = next((parts[i + 1] for i in range(1, len(parts) - 1, 2) if parts[i] == backend), '')
    pick = lambda pat: (re.search(pat, section) or [None, None])[1]
    return {'api': pick(r'--api-server-count (\d+)'), 'hw': pick(r'"hw_decoders":(\d+)'),
            'ipc': pick(r'--mm-ipc-gpu-memory-gb ([\d.]+)'), 'util': pick(r'--gpu-memory-utilization ([\d.]+)'),
            'seqs': pick(r'--max-num-seqs (\d+)'), 'mlen': pick(r'--max-model-len (\d+)'),
            'quant': pick(r'--quantization (\w+)')}


def num(v):
    if v is None:
        return None
    f = float(v)
    return int(f) if f.is_integer() else f


def load(label, d):
    rows = []
    for r in json.load(open(os.path.join(d, 'summary.json')))['results']:
        sub = next(iter(glob.glob(os.path.join(d, f"*_{r['gpu_count']}gpu_tp{r['tensor_parallel_size']}"))), None)
        info = {}
        if sub and os.path.isfile(os.path.join(sub, 'run_info.json')):
            info = json.load(open(os.path.join(sub, 'run_info.json')))
        for b, by_conc in r['backends'].items():
            ls = launch_settings(sub, b)
            for conc, x in by_conc.items():
                pynv = b == 'pynvvideocodec'
                rows.append({
                    '机器': label, '模型': r['model_name'], 'TP': r['tensor_parallel_size'], '视频时长(s)': r['duration_seconds'],
                    'GPU数': r['gpu_count'], '副本数': r['replicas'], '编码': r['codec'].upper().replace('H', 'H.'),
                    '分辨率': r['resolution'], '解码后端': BACKEND[b], '并发/副本': int(conc),
                    '请求数/副本': x['num_prompts_per_replica'], '完成请求': x['completed'], '失败请求': x['failed'],
                    '请求吞吐(req/s)': x['request_throughput'], '输出吞吐(tokens/s)': x['output_throughput'],
                    '吞吐/GPU(req/s)': x['request_throughput'] / r['gpu_count'], '平均TTFT(ms)': x['mean_ttft_ms'],
                    '平均输入token/请求': x['input_tokens_per_request'], '平均输出token/请求': x['output_tokens_per_request'],
                    '总输入token': x['total_input_tokens'], '总输出token': x['total_output_tokens'],
                    '抽取帧数': info.get('frames'), '输出长度上限(max tokens)': info.get('output_tokens'),
                    '最大模型长度(MAX_MODEL_LEN)': num(ls.get('mlen')), 'API_SERVER_COUNT': num(ls.get('api')),
                    'HW_DECODERS(仅PyNv)': num(ls.get('hw')) if pynv else NA,
                    'MM_IPC_GB(仅PyNv)': num(ls.get('ipc')) if pynv else NA,
                    '主机逻辑CPU数': r['logical_cpus'], '主机CPU利用率(%)': x['host_cpu_util_pct'],
                    '主机CPU忙核数': x['host_cpu_busy_cores'], 'NVDEC平均利用率(%)': x['nvdec_mean_util_pct'],
                    'NVDEC最大利用率(%)': x['nvdec_max_util_pct'], '视频文件': r['video_file'], '结果目录': os.path.basename(d.rstrip('/')),
                    '_util': ls.get('util'), '_seqs': ls.get('seqs'), '_quant': ls.get('quant')})
    return rows


def style_header(ws):
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color='FFFFFF'), PatternFill('solid', fgColor='1F4E78')
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[1].height = 32


def main(out, specs):
    labels = [s.split('=', 1)[0] for s in specs]
    rows = []
    for s in specs:
        label, d = s.split('=', 1)
        rows += load(label, d)
    order = {l: i for i, l in enumerate(labels)}
    rows.sort(key=lambda v: (order[v['机器']], v['视频时长(s)'], v['GPU数'], v['编码'], int(v['分辨率'][:-1]), v['解码后端']))
    head = ['机器', '模型', 'TP', '视频时长(s)', 'GPU数'] + (['副本数'] if any(r['副本数'] != r['GPU数'] for r in rows) else []) + [
        '编码', '分辨率', '解码后端', '并发/副本', '请求数/副本', '完成请求', '失败请求', '请求吞吐(req/s)', '输出吞吐(tokens/s)',
        '吞吐/GPU(req/s)', '平均TTFT(ms)', '平均输入token/请求', '平均输出token/请求', '总输入token', '总输出token', '抽取帧数',
        '输出长度上限(max tokens)', '最大模型长度(MAX_MODEL_LEN)', 'API_SERVER_COUNT', 'HW_DECODERS(仅PyNv)', 'MM_IPC_GB(仅PyNv)',
        '主机逻辑CPU数', '主机CPU利用率(%)', '主机CPU忙核数', 'NVDEC平均利用率(%)', 'NVDEC最大利用率(%)', '视频文件', '结果目录']
    fills = {l: PatternFill('solid', fgColor=PALETTE[i % len(PALETTE)]) for i, l in enumerate(labels)}
    fmt = {'请求吞吐(req/s)': '0.00', '输出吞吐(tokens/s)': '0', '吞吐/GPU(req/s)': '0.00', '平均TTFT(ms)': '0',
           '平均输入token/请求': '0.0', '平均输出token/请求': '0.0', '总输入token': '#,##0', '总输出token': '#,##0',
           '主机CPU利用率(%)': '0.0', '主机CPU忙核数': '0.0', 'NVDEC平均利用率(%)': '0.00', 'NVDEC最大利用率(%)': '0.0'}
    wb = Workbook()
    ws = wb.active
    ws.title = '原始数据'
    ws.append(head)
    for r in rows:
        ws.append([r[h] for h in head])
    style_header(ws)
    for row in ws.iter_rows(min_row=2):
        row[0].fill = fills[row[0].value]
        for i, h in enumerate(head):
            if h in fmt:
                row[i].number_format = fmt[h]
            if r_na := (row[i].value == NA):
                row[i].alignment = Alignment(horizontal='right')
    ws.freeze_panes = get_column_letter(head.index('解码后端') + 2) + '2'
    ws.auto_filter.ref = ws.dimensions
    for i, h in enumerate(head, 1):
        ws.column_dimensions[get_column_letter(i)].width = 34 if h in ('视频文件', '结果目录') else max(10, min(len(h) * 2 + 2, 24))

    idx = {(r['机器'], r['视频时长(s)'], r['GPU数'], r['编码'], r['分辨率'], r['解码后端']): r for r in rows}
    w2 = wb.create_sheet('PyNv÷OpenCV比值')
    h2 = ['机器', '视频时长(s)', 'GPU数', '编码', '分辨率', 'OpenCV吞吐(req/s)', 'PyNv吞吐(req/s)', '吞吐比', 'OpenCV TTFT(ms)',
          'PyNv TTFT(ms)', 'TTFT比', 'OpenCV CPU忙核数', 'PyNv CPU忙核数', 'CPU忙核数比', 'PyNv NVDEC平均利用率(%)']
    w2.append(h2)
    for r in rows:
        if r['解码后端'] != 'OpenCV':
            continue
        p = idx.get((r['机器'], r['视频时长(s)'], r['GPU数'], r['编码'], r['分辨率'], 'PyNvVideoCodec'))
        if p is None:
            continue
        T, TT, CB = '请求吞吐(req/s)', '平均TTFT(ms)', '主机CPU忙核数'
        w2.append([r['机器'], r['视频时长(s)'], r['GPU数'], r['编码'], r['分辨率'], r[T], p[T], p[T] / r[T], r[TT], p[TT], p[TT] / r[TT],
                   r[CB], p[CB], p[CB] / r[CB], p['NVDEC平均利用率(%)']])
    style_header(w2)
    for row in w2.iter_rows(min_row=2):
        row[0].fill = fills[row[0].value]
        for c in row[5:]:
            c.number_format = '0' if c.column in (9, 10) else '0.0' if c.column in (12, 13, 15) else '0.00'
        for c in (row[7], row[10], row[13]):
            c.number_format = '0.00"×"'
    w2.freeze_panes = 'F2'
    w2.auto_filter.ref = w2.dimensions
    for i in range(1, len(h2) + 1):
        w2.column_dimensions[get_column_letter(i)].width = 14

    w3 = wb.create_sheet('说明')
    first = rows[0]
    lines = ['数据来源：各测试目录的 summary.json、startup.log、run_info.json；每行 = 机器 × 视频时长 × GPU数 × 编码 × 分辨率 × 解码后端']
    for l in labels:
        rs = [r for r in rows if r['机器'] == l]
        lines.append(f"机器 {l}：{rs[0]['结果目录']}；逻辑 CPU {rs[0]['主机逻辑CPU数']}；视频时长 {sorted({r['视频时长(s)'] for r in rs})} s；GPU 档位 {sorted({r['GPU数'] for r in rs})}")
    uniq = lambda k: sorted({str(r[k]) for r in rows if r.get(k) is not None})
    lines += ['启动参数取自 startup.log：API_SERVER_COUNT=' + '/'.join(uniq('API_SERVER_COUNT')) + '；HW_DECODERS=' + '/'.join(sorted({str(r['HW_DECODERS(仅PyNv)']) for r in rows if r['HW_DECODERS(仅PyNv)'] not in (NA, None)}))
              + '；MM_IPC_GB=' + '/'.join(sorted({str(r['MM_IPC_GB(仅PyNv)']) for r in rows if r['MM_IPC_GB(仅PyNv)'] not in (NA, None)}))
              + '；GPU_MEM_UTIL=' + '/'.join(uniq('_util')) + '；MAX_NUM_SEQS=' + '/'.join(uniq('_seqs')) + '；量化=' + '/'.join(uniq('_quant')),
              'HW_DECODERS 和 MM_IPC_GB 只在 PyNvVideoCodec 启动时传入，OpenCV 行标注“不适用”；这些参数对性能的影响未单独测试',
              '“平均/总输入输出 token”为实测值（summary.json）；“抽取帧数”“输出长度上限”来自 run_info.json，“最大模型长度”来自 startup.log 的 --max-model-len',
              '请求吞吐和输出吞吐为所有副本之和；平均 TTFT 为各副本平均；吞吐/GPU = 请求吞吐 ÷ GPU 数',
              '主机 CPU 指标来自主机 /proc/stat，为整台主机统计，不是容器独占；NVDEC 利用率仅 PyNvVideoCodec 有意义（OpenCV 恒为 0）',
              '比值 = PyNvVideoCodec ÷ OpenCV；吞吐比 > 1 表示 PyNv 更快，TTFT 比和 CPU 忙核数比 < 1 表示 PyNv 更好']
    for line in lines:
        w3.append([line])
    w3.column_dimensions['A'].width = 170
    wb.save(out)
    miss = [h for h in ('抽取帧数', 'API_SERVER_COUNT', '最大模型长度(MAX_MODEL_LEN)') if any(r[h] is None for r in rows)]
    print(f'{out}: {len(rows)} rows, {len(w2["A"]) - 1} ratio rows' + (f'; 缺少 {miss}（对应目录没有 startup.log/run_info.json）' if miss else ''))


if __name__ == '__main__':
    if len(sys.argv) < 3 or any('=' not in a for a in sys.argv[2:]):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
