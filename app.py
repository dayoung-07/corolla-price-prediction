"""Estimate a Toyota Corolla asking price from vehicle details."""

from pathlib import Path
import math

import joblib
import pandas as pd

DATA_URL = "https://gedeck.github.io/DS-6030/datasets/homework/ToyotaCorolla.csv.gz"
FEATURES = ["Age_08_04", "KM", "HP", "Automatic", "Fuel_Type"]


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


def read_vehicle():
    return pd.DataFrame([{
        "Age_08_04": read_number("차량 연식 (개월): "),
        "KM": read_number("주행거리 (km): "),
        "HP": read_number("마력 (HP): "),
        "Automatic": read_automatic(),
        "Fuel_Type": read_fuel_type(),
    }])


def predict_price(model, vehicle):
    return model.predict(vehicle)[0]


def read_menu_choice():
    while True:
        choice = input("메뉴 선택 (1/2/3): ").strip()
        if choice in {"1", "2", "3"}:
            return choice
        print("1, 2, 3 중 하나를 입력해 주세요.")


def recommend_vehicles(model, budget):
    try:
        candidates = pd.read_csv(DATA_URL, usecols=FEATURES)
    except Exception:
        print("공개 코롤라 데이터를 불러오지 못했습니다. 인터넷 연결을 확인해 주세요.")
        return

    candidates = candidates.dropna().drop_duplicates().copy()
    candidates["Predicted_Price"] = model.predict(candidates)
    candidates = candidates[candidates["Predicted_Price"] <= budget]
    candidates = candidates.sort_values("Predicted_Price", ascending=False).head(5)

    if candidates.empty:
        print("입력한 예산 이하의 추천 후보가 없습니다.")
        return

    print("예산에 가까운 추천 후보:")
    for _, vehicle in candidates.iterrows():
        automatic = "예" if vehicle["Automatic"] == 1 else "아니요"
        print(
            f"연식 {vehicle['Age_08_04']:,.0f}개월 | "
            f"주행거리 {vehicle['KM']:,.0f} km | "
            f"마력 {vehicle['HP']:,.0f} | 자동변속기 {automatic} | "
            f"연료 {vehicle['Fuel_Type']} | "
            f"예상가 €{vehicle['Predicted_Price']:,.2f}"
        )


def main():
    model_path = Path(__file__).with_name("model.joblib")
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print("model.joblib을 찾을 수 없습니다. 먼저 'python train.py'를 실행해 주세요.")
        return

    print("1. 예상 가격 조회")
    print("2. 매물 가격 비교")
    print("3. 예산에 맞는 차량 조건 찾기")
    choice = read_menu_choice()

    if choice == "3":
        budget = read_number("예산 (유로): ")
        recommend_vehicles(model, budget)
        return

    vehicle = read_vehicle()
    estimated_price = predict_price(model, vehicle)
    print(f"예상 판매 제시가: €{estimated_price:,.2f}")

    if choice == "2":
        listing_price = read_number("판매자 제시 가격 (유로): ")
        difference = listing_price - estimated_price
        print(f"매물 가격: €{listing_price:,.2f}")
        if difference > 0:
            comparison = "높습니다"
        elif difference < 0:
            comparison = "낮습니다"
        else:
            comparison = "같습니다"

        if estimated_price == 0:
            print(f"예상가와의 차이: €{abs(difference):,.2f}, 백분율 계산 불가 (예상가 0)")
        else:
            percentage = abs(difference) / estimated_price * 100
            print(
                f"매물 가격은 예상가보다 €{abs(difference):,.2f} "
                f"({percentage:.2f}%) {comparison}."
            )


if __name__ == "__main__":
    main()