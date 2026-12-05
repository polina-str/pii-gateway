"""
Генерация синтетических данных с PII для Evidently AI и тестов.
Форматы соответствуют российским стандартам.
"""
import json
import random
from pathlib import Path
from faker import Faker
import typer
from loguru import logger

from pii_gateway.config import RAW_DATA_DIR

app = typer.Typer()


def get_gender_from_name(name: str) -> str:
    """
    Определяет пол по фамилии/отчеству.
    Возвращает 'male' или 'female'.
    """
    parts = name.split()
    if len(parts) < 2:
        return 'male'  # по умолчанию
    
    surname = parts[0]
    patronymic = parts[2] if len(parts) > 2 else ""
    
    # Женские фамилии заканчиваются на -а, -я (Иванова, Смирнова)
    # Женские отчества заканчиваются на -на (Ивановна, Петровна)
    if surname.endswith(('а', 'я')) or patronymic.endswith('на'):
        return 'female'
    return 'male'


def generate_russian_passport(fake: Faker) -> str:
    """Паспорт РФ: серия 4 цифры + номер 6 цифр (например '4510 123456')."""
    series = f"{fake.random_int(1000, 9999)}"
    number = f"{fake.random_int(100000, 999999)}"
    return f"{series} {number}"


def generate_inn(fake: Faker) -> str:
    """ИНН: 10 цифр (юрлицо) или 12 цифр (физлицо)."""
    length = random.choice([10, 12])
    return "".join([str(fake.random_digit()) for _ in range(length)])


def generate_snils(fake: Faker) -> str:
    """СНИЛС: XXX-XXX-XXX XX (9 цифр + 2 контрольные)."""
    part1 = f"{fake.random_int(100, 999)}"
    part2 = f"{fake.random_int(100, 999)}"
    part3 = f"{fake.random_int(100, 999)}"
    check = f"{fake.random_int(10, 99)}"
    return f"{part1}-{part2}-{part3} {check}"


def generate_russian_phone(fake: Faker) -> str:
    """Телефон РФ: +7 (9XX) XXX-XX-XX или 8 (9XX) XXX-XX-XX."""
    prefix = random.choice(["+7", "8"])
    code = fake.random_int(900, 999)
    part1 = fake.random_int(100, 999)
    part2 = fake.random_int(10, 99)
    part3 = fake.random_int(10, 99)
    return f"{prefix} ({code}) {part1}-{part2}-{part3}"


def clean_address_prefix(city: str) -> str:
    """Убирает двойные префиксы типа 'г. п.' или 'г. г.'."""
    # Если город начинается с "г. " или "п. ", оставляем как есть
    # Иначе добавляем "г. "
    if city.startswith(('г. ', 'п. ', 'с. ', 'ст. ')):
        return city
    return f"г. {city}"


def clean_street_prefix(street: str) -> str:
    """Убирает двойные префиксы типа 'ул. пр.'."""
    # Оставляем только первый префикс
    if street.startswith(('ул. ', 'пр. ', 'пер. ', 'бул. ', 'наб. ')):
        return street
    return f"ул. {street}"


# Шаблоны документов с согласованием рода
TEMPLATES_MALE = [
    (
        "Гражданин {person}, паспорт {passport}, ИНН {inn}, СНИЛС {snils}, "
        "телефон {phone}, проживает по адресу: {city}, {street}, д. {building}."
    ),
    (
        "Сотрудник {person}, паспорт серия и номер {passport}, ИНН {inn}, "
        "СНИЛС {snils}. Контактный телефон: {phone}. "
        "Адрес регистрации: {city}, {street}, дом {building}, кв. {apt}."
    ),
    (
        "Заявление от {person}. Паспорт: {passport}. ИНН: {inn}. "
        "СНИЛС: {snils}. Телефон для связи: {phone}. "
        "Город проживания: {city}."
    ),
    (
        "Договор с гражданином {person} (паспорт {passport}, ИНН {inn}, "
        "СНИЛС {snils}). Контактный номер: {phone}. "
        "Адрес: {city}, {street}, д. {building}, кв. {apt}."
    ),
    (
        "Анкета заемщика: ФИО {person}, паспорт {passport}, ИНН {inn}, "
        "СНИЛС {snils}, тел. {phone}. Место жительства: {city}, {street}, д. {building}."
    ),
]

TEMPLATES_FEMALE = [
    (
        "Гражданка {person}, паспорт {passport}, ИНН {inn}, СНИЛС {snils}, "
        "телефон {phone}, проживает по адресу: {city}, {street}, д. {building}."
    ),
    (
        "Сотрудница {person}, паспорт серия и номер {passport}, ИНН {inn}, "
        "СНИЛС {snils}. Контактный телефон: {phone}. "
        "Адрес регистрации: {city}, {street}, дом {building}, кв. {apt}."
    ),
    (
        "Заявление от {person}. Паспорт: {passport}. ИНН: {inn}. "
        "СНИЛС: {snils}. Телефон для связи: {phone}. "
        "Город проживания: {city}."
    ),
    (
        "Договор с гражданкой {person} (паспорт {passport}, ИНН {inn}, "
        "СНИЛС {snils}). Контактный номер: {phone}. "
        "Адрес: {city}, {street}, д. {building}, кв. {apt}."
    ),
    (
        "Анкета заемщика: ФИО {person}, паспорт {passport}, ИНН {inn}, "
        "СНИЛС {snils}, тел. {phone}. Место жительства: {city}, {street}, д. {building}."
    ),
]


@app.command()
def generate(
    num_samples: int = typer.Option(200, help="Количество синтетических примеров"),
    output_path: Path = typer.Option(
        RAW_DATA_DIR / "synthetic_pii.jsonl",
        help="Путь к выходному файлу",
    ),
    seed: int = typer.Option(42, help="Seed для воспроизводимости"),
):
    """
    Генерирует сырые тексты с российскими PII-данными:
    ФИО, паспорт, ИНН, СНИЛС, телефон, адрес.
    """
    fake = Faker("ru_RU")
    Faker.seed(seed)
    random.seed(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Генерация {num_samples} синтетических примеров (seed={seed})...")

    records = []
    for i in range(num_samples):
        person = fake.name()
        gender = get_gender_from_name(person)
        
        passport = generate_russian_passport(fake)
        inn = generate_inn(fake)
        snils = generate_snils(fake)
        phone = generate_russian_phone(fake)
        
        city = clean_address_prefix(fake.city())
        street = clean_street_prefix(fake.street_name())
        building = str(fake.random_int(1, 200))
        apt = str(fake.random_int(1, 300))

        # Выбираем шаблон в зависимости от пола
        templates = TEMPLATES_FEMALE if gender == 'female' else TEMPLATES_MALE
        text = random.choice(templates).format(
            person=person,
            passport=passport,
            inn=inn,
            snils=snils,
            phone=phone,
            city=city,
            street=street,
            building=building,
            apt=apt,
        )

        record = {
            "id": i,
            "text": text,
            "source": "synthetic_faker_ru",
            "gender": gender,
            "pii_types": ["PER", "PASSPORT", "INN", "SNILS", "PHONE", "LOC"],
        }
        records.append(record)

    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.success(f"Сохранено {num_samples} примеров в {output_path}")
    logger.info(f"Размер файла: {output_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    app()