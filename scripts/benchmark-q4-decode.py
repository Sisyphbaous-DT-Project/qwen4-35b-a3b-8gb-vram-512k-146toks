import argparse
import json
import pathlib
import queue
import subprocess
import threading
import time

from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader


loader = SourceFileLoader("q4_benchmark", str(pathlib.Path(__file__).with_name("benchmark-q4.py")))
tools = module_from_spec(spec_from_loader(loader.name, loader))
loader.exec_module(tools)


def send(process, output, tokens, count, anchor, options):
    emitted = []
    first = None
    started = time.monotonic()

    def on_token(token):
        nonlocal first
        if first is None:
            first = time.monotonic() - started
        emitted.append(token)

    option_text = ' '.join(f'{key}={value}' for key, value in options.items())
    line = f'GEN {count} pin={anchor} temperature=0 {option_text} ' + ','.join(map(str, tokens))
    process.stdin.write(line + '\n')
    process.stdin.flush()
    done = tools.wait_for(output, 'DONE ', 600, on_token).split()
    result = {
        'prompt': int(done[2]), 'reused': int(done[8]), 'new': int(done[14]),
        'out': len(emitted), 'first_s': first, 'wall_s': time.monotonic() - started,
        'prefill_ms': float(done[3]), 'decode_ms': float(done[4]),
        'accepted': int(done[6]), 'offered': int(done[7]), 'file_reads': int(done[12]),
        'finish': done[5],
    }
    result['decode_tps'] = result['out'] * 1000 / result['decode_ms']
    result['prefill_tps'] = result['new'] * 1000 / result['prefill_ms'] if result['prefill_ms'] else 0.0
    return result, emitted


def measure(model_root, strata_root, variant, cases, tokenizer, screen, log_file, out):
    name = variant['name']
    cmd, env = tools.start_config(model_root, strata_root, tools.BASE_CONFIG, variant)
    with log_file.open('x', encoding='utf-8') as log:
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                   text=True, encoding='ascii', errors='replace', env=env)
        output = queue.Queue()
        threading.Thread(target=tools.read_output, args=(process.stdout, output), daemon=True).start()
        try:
            ready = tools.wait_for(output, 'READY ', 150).split()
            if ready[1] != '524288':
                raise RuntimeError(f'expected a 512K window, received {ready[1]}')
            startup = tools.read_boot(log_file)
            print(name, 'ready', startup, flush=True)
            for depth, ids, _, expected in cases:
                print(name, depth, 'begin', len(ids), flush=True)
                anchor = len(ids) - 16
                # Each variant begins with an identical cold prompt. The retained prefix supports repeated decode probes.
                repeats = screen if variant.get('pcie_sweep') else ({}, {})
                requests = [('fresh', {}, 128)] + [('cached', opts, 192) for opts in repeats]
                for index, (phase, opts, count) in enumerate(requests):
                    result, tokens = send(process, output, ids, count, anchor, opts)
                    text = tokenizer.decode(tokens)
                    result.update({'arm': name, 'phase': phase, 'context': depth, 'round': index,
                                   'pcie_frac': opts.get('pcie_frac', 'auto'), 'quality_n': len(expected),
                                   'quality_passed': sum(code in text for code in expected), **startup})
                    line = json.dumps(result)
                    print(line, flush=True)
                    out.write(line + '\n')
                    out.flush()
        finally:
            tools.stop_engine(process)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', type=pathlib.Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--depth', type=int, nargs='+', default=[16384])
    parser.add_argument('--seed', type=int, default=714276)
    args = parser.parse_args()
    model_root, strata_root = tools.benchmark_roots(parser)
    variants = json.loads(args.variants.read_text(encoding='utf-8'))
    config = tools.expand_paths(json.loads(tools.BASE_CONFIG.read_text(encoding='utf-8')), model_root, strata_root)
    tokenizer = tools.load_tokenizer(strata_root, pathlib.Path(config['tokenizer']))
    cases = list(tools.long_cases(tokenizer, args.depth, args.seed, False))
    screen = ({}, {'pcie_frac': 0.0}, {'pcie_frac': 0.35}, {'pcie_frac': 0.20}, {})
    results = model_root / 'runtime'
    results.mkdir(parents=True, exist_ok=True)
    with (results / (args.tag + '.jsonl')).open('x', encoding='utf-8') as out:
        for variant in variants:
            try:
                measure(model_root, strata_root, variant, cases, tokenizer, screen,
                        results / f'{args.tag}-{variant["name"]}.log', out)
            except (OSError, RuntimeError, TimeoutError, queue.Empty) as error:
                print(variant['name'], type(error).__name__, str(error), flush=True)


if __name__ == '__main__':
    main()
