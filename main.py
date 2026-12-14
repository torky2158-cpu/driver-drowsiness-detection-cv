"""Start the driver monitor from a webcam or video file."""
import argparse

from driver_monitor.pipeline import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video")
    parser.add_argument("--cnn", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
