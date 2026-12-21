"""Reproduce the published 51A to 1T itinerary using a frozen schedule."""

from pathlib import Path

from peartree.routing import build_timetable, route

FEED = Path(__file__).resolve().parent / 'data' / 'ac_transit_walkthrough.zip'
ORIGIN = 'santa-clara-mozart'
TRANSFER_FROM = '51a-alight'
TRANSFER_TO = '1t-board'
DESTINATION = '10th-avenue-sb'


def main():
    timetable = build_timetable(FEED, footpaths=[(TRANSFER_FROM, TRANSFER_TO, 300)])
    journey, = route(timetable, ORIGIN, DESTINATION, 8 * 3600 + 30 * 60,
                     max_transfers=1, max_walk_seconds=300)
    for leg in journey.legs:
        print(f'{leg.mode:4} {leg.route_id or "":3}  {leg.from_stop_id} → '
              f'{leg.to_stop_id}  {leg.duration / 60:g} min')
    print(f'Elapsed {journey.elapsed / 60:g} minutes, {journey.transfers} transfer')


if __name__ == '__main__':
    main()
