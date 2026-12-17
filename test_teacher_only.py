"""Legacy teacher_only command. New experiments can use test.py directly."""
from test import main


if __name__ == "__main__":
    main(force_mode="teacher_only", default="config_teacher_only.py")
