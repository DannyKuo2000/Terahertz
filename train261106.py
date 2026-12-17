"""Legacy teacher_student command. New experiments can use train.py directly."""
from train import main


if __name__ == "__main__":
    main(force_mode="teacher_student")
