from datetime import datetime

import requests

URL = "http://localhost:8000/post/recommendations/"
PARAMS = {
    "user_id": 123,
    "dt": datetime.now().replace(microsecond=0).isoformat(),
    "limit": 10,
}


def main() -> None:
    response = requests.get(URL, params=PARAMS, timeout=30)
    print("Status:", response.status_code)
    print(response.json())


if __name__ == "__main__":
    main()
