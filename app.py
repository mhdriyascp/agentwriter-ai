import os
from dotenv import load_dotenv

load_dotenv()


def main():
    print(f"Environment: {os.getenv('APP_ENV', 'development')}")


if __name__ == "__main__":
    main()
