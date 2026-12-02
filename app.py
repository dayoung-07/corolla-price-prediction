"""Estimate a Toyota Corolla asking price from vehicle details."""

from pathlib import Path
import math

import joblib
import pandas as pd


def read_number(prompt):
    while True:
        try:
            value = float(input(prompt))
            if math.isfinite(value) and value >= 0:
                return value
        except ValueError:
            pass
        print("0 이상의 숫자를 입력해 주세요.")


def read_automatic():
    yes_values = {"y", "yes", "예", "네", "1"}
    no_values = {"n", "no", "아니요", "아니오", "0"}
    while True:
        value = input("자동변속기 여부 (예/아니요): ").strip().lower()
        if value in yes_values:
            return 1
        if value in no_values:
            return 0
        print("예 또는 아니요로 입력해 주세요.")


def read_fuel_type():
    fuel_types = {"petrol": "Petrol", "diesel": "Diesel", "cng": "CNG"}
    while True:
        value = input("연료 유형 (Petrol/Diesel/CNG): ").strip().lower()
        if value in fuel_types:
            return fuel_types[value]
        print("Petrol, Diesel, CNG 중 하나를 입력해 주세요.")


def main():
    model_path = Path(__file__).with_name("model.joblib")
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print("model.joblib을 찾을 수 없습니다. 먼저 'python train.py'를 실행해 주세요.")
        return

    vehicle = pd.DataFrame([{
        "Age_08_04": read_number("차량 연식 (개월): "),
        "KM": read_number("주행거리 (km): "),
        "HP": read_number("마력 (HP): "),
        "Automatic": read_automatic(),
        "Fuel_Type": read_fuel_type(),
    }])
    estimated_price = model.predict(vehicle)[0]
    print(f"예상 판매 제시가: €{estimated_price:,.2f}")


if __name__ == "__main__":
    main()