"""Budgeted ordinary SINQ selection."""
import argparse
from pathlib import Path
import sys
import time

from .schemas import DEFAULT_BUDGET, load_config, parse_budget


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error('duplicate ' + option_string)
        setattr(namespace, self.dest, values)


def main(argv=None):
    start = time.monotonic_ns()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('--output', required=True, action=Once, type=Path)
    parser.add_argument('--budget', default=None, action=Once, metavar='N|DURATION',
                        help=f'unique candidates (default {DEFAULT_BUDGET}) or duration such as 30m')
    args = parser.parse_args(argv)
    budget = DEFAULT_BUDGET if args.budget is None else args.budget
    try:
        parse_budget(budget)
        from .selection import select
        result = select(load_config(args.inputs), args.output, budget, start)
        if result['warning']:
            print(result['warning'], file=sys.stderr)
        print(f"{result['winner']} full KLD {result['winner_full_kld']!r}, "
              f"stock {result['stock_full_kld']!r}, delta {result['delta']:+.17g}, "
              f"{result['stop_reason']}, {result['directory']}")
        return 0
    except Exception as error:
        print(f'SINQ selection failed ({type(error).__name__}) {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
