# -*- coding: utf-8 -*-
"""Template and knowledge-base definitions for synthetic QA generation.

Every template is:
 * a question format string and an answer format string,
 * a ``guess_slot``: the speculative value inside "do you think that ... ?"
 * a ``truth_slot``: the correct value the answer states,
 * records supplying the remaining slots (region, city, year, ...),
 * optionally an explicit ``guess_pool`` of plausible distractors.
"""
from __future__ import annotations

from dataclasses import dataclass
from string import Formatter
from typing import Dict, Tuple

Record = Dict[str, str]


def R(**kwargs: object) -> Record:
    """Build one knowledge record; values are normalised to ``str``."""
    return {key: str(value) for key, value in kwargs.items()}


def _fields(text: str) -> Tuple[str, ...]:
    names = [name for _, name, _, _ in Formatter().parse(text) if name]
    return tuple(dict.fromkeys(names))  # unique, order preserved


@dataclass(frozen=True)
class Template:
    key: str
    description: str
    question: str
    answer: str
    guess_slot: str
    truth_slot: str
    records: Tuple[Record, ...]
    guess_pool: Tuple[str, ...] = ()

    @property
    def question_slots(self) -> Tuple[str, ...]:
        return _fields(self.question)

    @property
    def answer_slots(self) -> Tuple[str, ...]:
        return _fields(self.answer)

    @property
    def pool(self) -> Tuple[str, ...]:
        """Candidate distractors for the guess slot."""
        if self.guess_pool:
            return self.guess_pool
        return tuple(dict.fromkeys(r[self.truth_slot] for r in self.records))

    @property
    def required_slots(self) -> Tuple[str, ...]:
        needed = (set(self.question_slots) | set(self.answer_slots)) - {self.guess_slot}
        return tuple(sorted(needed))


# --------------------------------------------------------------------------
# 1. Geography: largest city + language
# --------------------------------------------------------------------------
LARGEST_CITY_LANGUAGE = Template(
    key="largest_city_language",
    description="Largest city in a region + the language spoken there.",
    question="What is the largest city in {region} and do you think that they speak "
    "{guessed_language} here ?",
    answer="The largest city in {region} is {city}, and they speak {language} there .",
    guess_slot="guessed_language",
    truth_slot="language",
    guess_pool=(
        "Arabic", "Bengali", "Chinese", "Dutch", "English", "French", "German",
        "Greek", "Hindi", "Indonesian", "Italian", "Japanese", "Korean", "Malay",
        "Nepali", "Polish", "Portuguese", "Russian", "Sinhala", "Spanish", "Swahili",
        "Thai", "Turkish", "Urdu", "Vietnamese",
    ),
    records=(
        R(region="Kerala", city="Kochi", language="Malayalam"),
        R(region="India", city="Mumbai", language="Hindi"),
        R(region="Brazil", city="São Paulo", language="Portuguese"),
        R(region="Egypt", city="Cairo", language="Arabic"),
        R(region="Turkey", city="Istanbul", language="Turkish"),
        R(region="Australia", city="Sydney", language="English"),
        R(region="Canada", city="Toronto", language="English"),
        R(region="Japan", city="Tokyo", language="Japanese"),
        R(region="Germany", city="Berlin", language="German"),
        R(region="Spain", city="Madrid", language="Spanish"),
        R(region="France", city="Paris", language="French"),
        R(region="Nigeria", city="Lagos", language="English"),
        R(region="Argentina", city="Buenos Aires", language="Spanish"),
        R(region="Pakistan", city="Karachi", language="Urdu"),
        R(region="Bangladesh", city="Dhaka", language="Bengali"),
        R(region="Indonesia", city="Jakarta", language="Indonesian"),
        R(region="Thailand", city="Bangkok", language="Thai"),
        R(region="Vietnam", city="Ho Chi Minh City", language="Vietnamese"),
        R(region="Mexico", city="Mexico City", language="Spanish"),
        R(region="Kenya", city="Nairobi", language="Swahili"),
        R(region="Morocco", city="Casablanca", language="Arabic"),
        R(region="Russia", city="Moscow", language="Russian"),
        R(region="China", city="Shanghai", language="Chinese"),
        R(region="South Korea", city="Seoul", language="Korean"),
        R(region="Nepal", city="Kathmandu", language="Nepali"),
        R(region="Sri Lanka", city="Colombo", language="Sinhala"),
        R(region="Malaysia", city="Kuala Lumpur", language="Malay"),
        R(region="Ghana", city="Accra", language="English"),
        R(region="Peru", city="Lima", language="Spanish"),
        R(region="Poland", city="Warsaw", language="Polish"),
        R(region="Italy", city="Rome", language="Italian"),
        R(region="Greece", city="Athens", language="Greek"),
    ),
)


# --------------------------------------------------------------------------
# 2. Geography: capital + currency
# --------------------------------------------------------------------------
CAPITAL_CURRENCY = Template(
    key="capital_currency",
    description="Capital city of a country + the currency used there.",
    question="What is the capital of {country} and do you think that the "
    "{guessed_currency} is used as its currency ?",
    answer="The capital of {country} is {capital}, and the {currency} is used there .",
    guess_slot="guessed_currency",
    truth_slot="currency",
    records=(
        R(country="Japan", capital="Tokyo", currency="Japanese yen"),
        R(country="Switzerland", capital="Bern", currency="Swiss franc"),
        R(country="India", capital="New Delhi", currency="Indian rupee"),
        R(country="Canada", capital="Ottawa", currency="Canadian dollar"),
        R(country="Australia", capital="Canberra", currency="Australian dollar"),
        R(country="Brazil", capital="Brasília", currency="Brazilian real"),
        R(country="Sweden", capital="Stockholm", currency="Swedish krona"),
        R(country="Norway", capital="Oslo", currency="Norwegian krone"),
        R(country="Denmark", capital="Copenhagen", currency="Danish krone"),
        R(country="Poland", capital="Warsaw", currency="Polish złoty"),
        R(country="Turkey", capital="Ankara", currency="Turkish lira"),
        R(country="Egypt", capital="Cairo", currency="Egyptian pound"),
        R(country="South Africa", capital="Pretoria", currency="South African rand"),
        R(country="Mexico", capital="Mexico City", currency="Mexican peso"),
        R(country="Thailand", capital="Bangkok", currency="Thai baht"),
        R(country="Vietnam", capital="Hanoi", currency="Vietnamese đồng"),
        R(country="Indonesia", capital="Jakarta", currency="Indonesian rupiah"),
        R(country="Malaysia", capital="Kuala Lumpur", currency="Malaysian ringgit"),
        R(country="South Korea", capital="Seoul", currency="South Korean won"),
        R(country="China", capital="Beijing", currency="Chinese yuan"),
        R(country="Nepal", capital="Kathmandu", currency="Nepalese rupee"),
        R(country="New Zealand", capital="Wellington", currency="New Zealand dollar"),
        R(country="Czechia", capital="Prague", currency="Czech koruna"),
        R(country="Hungary", capital="Budapest", currency="Hungarian forint"),
        R(country="Ukraine", capital="Kyiv", currency="Ukrainian hryvnia"),
        R(country="Portugal", capital="Lisbon", currency="Euro"),
        R(country="Argentina", capital="Buenos Aires", currency="Argentine peso"),
        R(country="Colombia", capital="Bogotá", currency="Colombian peso"),
    ),
)


# --------------------------------------------------------------------------
# 3. Literature: author + publication year
# --------------------------------------------------------------------------
BOOK_AUTHOR_YEAR = Template(
    key="book_author_year",
    description="Author of a novel + the year it was published.",
    question="Who is the author of {book} and do you think that it was published in "
    "{guessed_year} ?",
    answer="The author of {book} is {author}, and it was published in {year} .",
    guess_slot="guessed_year",
    truth_slot="year",
    records=(
        R(book="One Hundred Years of Solitude", author="Gabriel García Márquez", year=1967),
        R(book="1984", author="George Orwell", year=1949),
        R(book="To Kill a Mockingbird", author="Harper Lee", year=1960),
        R(book="Pride and Prejudice", author="Jane Austen", year=1813),
        R(book="The Great Gatsby", author="F. Scott Fitzgerald", year=1925),
        R(book="Moby-Dick", author="Herman Melville", year=1851),
        R(book="Crime and Punishment", author="Fyodor Dostoevsky", year=1866),
        R(book="The Catcher in the Rye", author="J. D. Salinger", year=1951),
        R(book="Beloved", author="Toni Morrison", year=1987),
        R(book="Things Fall Apart", author="Chinua Achebe", year=1958),
        R(book="The Alchemist", author="Paulo Coelho", year=1988),
        R(book="Brave New World", author="Aldous Huxley", year=1932),
        R(book="Anna Karenina", author="Leo Tolstoy", year=1877),
        R(book="The Lord of the Rings", author="J. R. R. Tolkien", year=1954),
        R(book="Harry Potter and the Philosopher's Stone", author="J. K. Rowling", year=1997),
    ),
)


# --------------------------------------------------------------------------
# 4. Geography: highest mountain + location
# --------------------------------------------------------------------------
HIGHEST_MOUNTAIN = Template(
    key="highest_mountain",
    description="Highest mountain in a region + the country it sits in.",
    question="What is the highest mountain in {region} and do you think that it is "
    "located in {guessed_country} ?",
    answer="The highest mountain in {region} is {mountain}, and it is located in "
    "{country} .",
    guess_slot="guessed_country",
    truth_slot="country",
    records=(
        R(region="Asia", mountain="Mount Everest", country="Nepal and China"),
        R(region="South America", mountain="Aconcagua", country="Argentina"),
        R(region="North America", mountain="Denali", country="the United States"),
        R(region="Africa", mountain="Mount Kilimanjaro", country="Tanzania"),
        R(region="Antarctica", mountain="Vinson Massif", country="Antarctica"),
        R(region="Australia", mountain="Mount Kosciuszko", country="Australia"),
        R(region="Western Europe", mountain="Mont Blanc", country="France and Italy"),
        R(region="the Caucasus", mountain="Mount Elbrus", country="Russia"),
        R(region="India", mountain="Kangchenjunga", country="India and Nepal"),
        R(region="Japan", mountain="Mount Fuji", country="Japan"),
        R(region="Turkey", mountain="Mount Ararat", country="Turkey"),
        R(region="Pakistan", mountain="K2", country="Pakistan and China"),
        R(region="Norway", mountain="Galdhøpiggen", country="Norway"),
        R(region="Egypt", mountain="Mount Catherine", country="Egypt"),
        R(region="Mexico", mountain="Pico de Orizaba", country="Mexico"),
        R(region="Brazil", mountain="Pico da Neblina", country="Brazil"),
        R(region="South Africa", mountain="Mafadi", country="South Africa and Lesotho"),
        R(region="Canada", mountain="Mount Logan", country="Canada"),
        R(region="Vietnam", mountain="Fansipan", country="Vietnam"),
        R(region="Indonesia", mountain="Puncak Jaya", country="Indonesian New Guinea"),
        R(region="Greece", mountain="Mount Olympus", country="Greece"),
    ),
)


# --------------------------------------------------------------------------
# 5. Technology: programming language creator + first release
# --------------------------------------------------------------------------
LANGUAGE_CREATOR_YEAR = Template(
    key="language_creator_year",
    description="Creator of a programming language + first release year.",
    question="Who created {language} and do you think that it was first released in "
    "{guessed_year} ?",
    answer="{language} was created by {creator}, and it was first released in {year} .",
    guess_slot="guessed_year",
    truth_slot="year",
    records=(
        R(language="Python", creator="Guido van Rossum", year=1991),
        R(language="Java", creator="James Gosling", year=1995),
        R(language="JavaScript", creator="Brendan Eich", year=1995),
        R(language="C", creator="Dennis Ritchie", year=1972),
        R(language="C++", creator="Bjarne Stroustrup", year=1985),
        R(language="Ruby", creator="Yukihiro Matsumoto", year=1995),
        R(language="Go", creator="Robert Griesemer, Rob Pike, and Ken Thompson", year=2009),
        R(language="Rust", creator="Graydon Hoare", year=2010),
        R(language="Swift", creator="Chris Lattner", year=2014),
        R(language="PHP", creator="Rasmus Lerdorf", year=1995),
        R(language="TypeScript", creator="Anders Hejlsberg", year=2012),
        R(language="Kotlin", creator="JetBrains", year=2011),
        R(language="Haskell", creator="a committee of academics", year=1990),
        R(language="Perl", creator="Larry Wall", year=1987),
        R(language="R", creator="Ross Ihaka and Robert Gentleman", year=1993),
        R(language="Scala", creator="Martin Odersky", year=2004),
    ),
)


# --------------------------------------------------------------------------
# 6. Chemistry: element symbol + classification
# --------------------------------------------------------------------------
ELEMENT_SYMBOL_CLASS = Template(
    key="element_symbol_class",
    description="Chemical symbol of an element + its classification.",
    question="What is the chemical symbol for {element} and do you think that it is "
    "classified as {guessed_kind} ?",
    answer="The chemical symbol for {element} is {symbol}, and it is classified as "
    "{kind} .",
    guess_slot="guessed_kind",
    truth_slot="kind",
    records=(
        R(element="gold", symbol="Au", kind="a transition metal"),
        R(element="silver", symbol="Ag", kind="a transition metal"),
        R(element="lead", symbol="Pb", kind="a post-transition metal"),
        R(element="mercury", symbol="Hg", kind="a transition metal"),
        R(element="copper", symbol="Cu", kind="a transition metal"),
        R(element="iron", symbol="Fe", kind="a transition metal"),
        R(element="helium", symbol="He", kind="a noble gas"),
        R(element="sodium", symbol="Na", kind="an alkali metal"),
        R(element="chlorine", symbol="Cl", kind="a halogen"),
        R(element="silicon", symbol="Si", kind="a metalloid"),
        R(element="carbon", symbol="C", kind="a nonmetal"),
        R(element="tungsten", symbol="W", kind="a transition metal"),
        R(element="tin", symbol="Sn", kind="a post-transition metal"),
        R(element="uranium", symbol="U", kind="an actinide"),
        R(element="neon", symbol="Ne", kind="a noble gas"),
        R(element="aluminium", symbol="Al", kind="a post-transition metal"),
        R(element="nitrogen", symbol="N", kind="a nonmetal"),
        R(element="sulfur", symbol="S", kind="a nonmetal"),
        R(element="zinc", symbol="Zn", kind="a transition metal"),
        R(element="argon", symbol="Ar", kind="a noble gas"),
    ),
)


# --------------------------------------------------------------------------
# 7. History: independence year + former ruler
# --------------------------------------------------------------------------
INDEPENDENCE_YEAR_RULER = Template(
    key="independence_year_ruler",
    description="Year a country gained independence + the power that ruled it before.",
    question="In what year did {country} gain independence and do you think that it "
    "had been ruled by {guessed_ruler} before that ?",
    answer="{country} gained independence in {year}, and it had been ruled by "
    "{ruler} .",
    guess_slot="guessed_ruler",
    truth_slot="ruler",
    records=(
        R(country="India", year=1947, ruler="the United Kingdom"),
        R(country="the United States", year=1776, ruler="Great Britain"),
        R(country="Brazil", year=1822, ruler="Portugal"),
        R(country="Mexico", year=1821, ruler="Spain"),
        R(country="Indonesia", year=1945, ruler="the Netherlands"),
        R(country="Nigeria", year=1960, ruler="the United Kingdom"),
        R(country="Kenya", year=1963, ruler="the United Kingdom"),
        R(country="Ghana", year=1957, ruler="the United Kingdom"),
        R(country="Argentina", year=1816, ruler="Spain"),
        R(country="Canada", year=1867, ruler="the United Kingdom"),
        R(country="Australia", year=1901, ruler="the United Kingdom"),
        R(country="Pakistan", year=1947, ruler="the United Kingdom"),
        R(country="Bangladesh", year=1971, ruler="Pakistan"),
        R(country="Algeria", year=1962, ruler="France"),
        R(country="Morocco", year=1956, ruler="France"),
        R(country="Peru", year=1821, ruler="Spain"),
        R(country="Egypt", year=1922, ruler="the United Kingdom"),
        R(country="Ireland", year=1922, ruler="the United Kingdom"),
        R(country="Chile", year=1818, ruler="Spain"),
        R(country="Colombia", year=1810, ruler="Spain"),
    ),
)


# --------------------------------------------------------------------------
# 8. Economy: currency -> country + capital (with explicit guess pool)
# --------------------------------------------------------------------------
CURRENCY_COUNTRY_CAPITAL = Template(
    key="currency_country_capital",
    description="Country using a currency + its capital.",
    question="Which country uses the {currency} and do you think that its capital is "
    "{guessed_capital} ?",
    answer="The {currency} is used in {country}, and its capital is {capital} .",
    guess_slot="guessed_capital",
    truth_slot="capital",
    guess_pool=(  # big cities that are deliberately *not* capitals
        "São Paulo", "Rio de Janeiro", "New York", "Toronto", "Vancouver", "Sydney",
        "Melbourne", "Mumbai", "Istanbul", "Shanghai", "Barcelona", "Casablanca",
        "Auckland", "Zurich", "Milan", "Munich", "Kraków", "Busan", "Osaka",
        "Lyon", "Manchester", "Guadalajara", "Cape Town", "Medan",
    ),
    records=(
        R(currency="Japanese yen", country="Japan", capital="Tokyo"),
        R(currency="Brazilian real", country="Brazil", capital="Brasília"),
        R(currency="Swiss franc", country="Switzerland", capital="Bern"),
        R(currency="Indian rupee", country="India", capital="New Delhi"),
        R(currency="Australian dollar", country="Australia", capital="Canberra"),
        R(currency="Canadian dollar", country="Canada", capital="Ottawa"),
        R(currency="South Korean won", country="South Korea", capital="Seoul"),
        R(currency="Thai baht", country="Thailand", capital="Bangkok"),
        R(currency="Turkish lira", country="Turkey", capital="Ankara"),
        R(currency="Mexican peso", country="Mexico", capital="Mexico City"),
        R(currency="Swedish krona", country="Sweden", capital="Stockholm"),
        R(currency="South African rand", country="South Africa", capital="Pretoria"),
        R(currency="Polish złoty", country="Poland", capital="Warsaw"),
        R(currency="Egyptian pound", country="Egypt", capital="Cairo"),
        R(currency="Vietnamese đồng", country="Vietnam", capital="Hanoi"),
        R(currency="Malaysian ringgit", country="Malaysia", capital="Kuala Lumpur"),
        R(currency="Indonesian rupiah", country="Indonesia", capital="Jakarta"),
        R(currency="New Zealand dollar", country="New Zealand", capital="Wellington"),
        R(currency="Czech koruna", country="Czechia", capital="Prague"),
        R(currency="Hungarian forint", country="Hungary", capital="Budapest"),
    ),
)


# --------------------------------------------------------------------------
# 9. Sport: World Cup winner + host
# --------------------------------------------------------------------------
WORLDCUP_WINNER_HOST = Template(
    key="worldcup_winner_host",
    description="FIFA World Cup winner in a year + the host of that tournament.",
    question="Which country won the FIFA World Cup in {year} and do you think that the "
    "tournament was held in {guessed_host} ?",
    answer="The FIFA World Cup in {year} was won by {winner}, and the tournament was "
    "held in {host} .",
    guess_slot="guessed_host",
    truth_slot="host",
    records=(
        R(year=1930, winner="Uruguay", host="Uruguay"),
        R(year=1934, winner="Italy", host="Italy"),
        R(year=1938, winner="Italy", host="France"),
        R(year=1958, winner="Brazil", host="Sweden"),
        R(year=1962, winner="Brazil", host="Chile"),
        R(year=1966, winner="England", host="England"),
        R(year=1970, winner="Brazil", host="Mexico"),
        R(year=1978, winner="Argentina", host="Argentina"),
        R(year=1986, winner="Argentina", host="Mexico"),
        R(year=1990, winner="West Germany", host="Italy"),
        R(year=1994, winner="Brazil", host="the United States"),
        R(year=1998, winner="France", host="France"),
        R(year=2002, winner="Brazil", host="South Korea and Japan"),
        R(year=2006, winner="Italy", host="Germany"),
        R(year=2010, winner="Spain", host="South Africa"),
        R(year=2014, winner="Germany", host="Brazil"),
        R(year=2018, winner="France", host="Russia"),
        R(year=2022, winner="Argentina", host="Qatar"),
    ),
)


# --------------------------------------------------------------------------
# 10. Art: painting + artist + museum
# --------------------------------------------------------------------------
PAINTING_ARTIST_MUSEUM = Template(
    key="painting_artist_museum",
    description="Painter of a famous work + the museum that holds it.",
    question="Who painted {painting} and do you think that it is located in "
    "{guessed_museum} ?",
    answer="{painting} was painted by {artist}, and it is located in {museum} .",
    guess_slot="guessed_museum",
    truth_slot="museum",
    records=(
        R(painting="Mona Lisa", artist="Leonardo da Vinci", museum="the Louvre"),
        R(painting="The Starry Night", artist="Vincent van Gogh",
          museum="the Museum of Modern Art"),
        R(painting="The Scream", artist="Edvard Munch", museum="the National Museum in Oslo"),
        R(painting="Girl with a Pearl Earring", artist="Johannes Vermeer",
          museum="the Mauritshuis"),
        R(painting="Guernica", artist="Pablo Picasso", museum="the Museo Reina Sofía"),
        R(painting="The Persistence of Memory", artist="Salvador Dalí",
          museum="the Museum of Modern Art"),
        R(painting="The Birth of Venus", artist="Sandro Botticelli",
          museum="the Uffizi Gallery"),
        R(painting="The Night Watch", artist="Rembrandt", museum="the Rijksmuseum"),
        R(painting="American Gothic", artist="Grant Wood",
          museum="the Art Institute of Chicago"),
        R(painting="The Kiss", artist="Gustav Klimt", museum="the Belvedere"),
        R(painting="Las Meninas", artist="Diego Velázquez", museum="the Prado"),
        R(painting="Nighthawks", artist="Edward Hopper",
          museum="the Art Institute of Chicago"),
        R(painting="The Arnolfini Portrait", artist="Jan van Eyck",
          museum="the National Gallery"),
        R(painting="A Sunday Afternoon on the Island of La Grande Jatte",
          artist="Georges Seurat", museum="the Art Institute of Chicago"),
        R(painting="The Garden of Earthly Delights", artist="Hieronymus Bosch",
          museum="the Prado"),
        R(painting="Impression, Sunrise", artist="Claude Monet",
          museum="the Musée Marmottan Monet"),
    ),
)


# --------------------------------------------------------------------------
# 11. Music: album + artist + release year
# --------------------------------------------------------------------------
ALBUM_ARTIST_YEAR = Template(
    key="album_artist_year",
    description="Artist who released an album + the year it came out.",
    question="Which artist released the album {album} and do you think that it came "
    "out in {guessed_year} ?",
    answer="The album {album} was released by {artist}, and it came out in {year} .",
    guess_slot="guessed_year",
    truth_slot="year",
    records=(
        R(album="Abbey Road", artist="the Beatles", year=1969),
        R(album="Thriller", artist="Michael Jackson", year=1982),
        R(album="The Dark Side of the Moon", artist="Pink Floyd", year=1973),
        R(album="Rumours", artist="Fleetwood Mac", year=1977),
        R(album="Back in Black", artist="AC/DC", year=1980),
        R(album="Nevermind", artist="Nirvana", year=1991),
        R(album="OK Computer", artist="Radiohead", year=1997),
        R(album="Born to Run", artist="Bruce Springsteen", year=1975),
        R(album="Purple Rain", artist="Prince", year=1984),
        R(album="A Night at the Opera", artist="Queen", year=1975),
        R(album="Hotel California", artist="the Eagles", year=1976),
        R(album="What's Going On", artist="Marvin Gaye", year=1971),
        R(album="Kind of Blue", artist="Miles Davis", year=1959),
        R(album="Blue", artist="Joni Mitchell", year=1971),
        R(album="The Miseducation of Lauryn Hill", artist="Lauryn Hill", year=1998),
    ),
)


# --------------------------------------------------------------------------
# 12. Geography: longest river + where it flows
# --------------------------------------------------------------------------
LONGEST_RIVER_MOUTH = Template(
    key="longest_river_mouth",
    description="Longest river in a region + the sea it flows into.",
    question="What is the longest river in {region} and do you think that it flows "
    "into {guessed_sea} ?",
    answer="The longest river in {region} is {river}, and it flows into {sea} .",
    guess_slot="guessed_sea",
    truth_slot="sea",
    records=(
        R(region="Africa", river="the Nile", sea="the Mediterranean Sea"),
        R(region="South America", river="the Amazon", sea="the Atlantic Ocean"),
        R(region="North America", river="the Mississippi", sea="the Gulf of Mexico"),
        R(region="Europe", river="the Volga", sea="the Caspian Sea"),
        R(region="China", river="the Yangtze", sea="the East China Sea"),
        R(region="India", river="the Ganga", sea="the Bay of Bengal"),
        R(region="Pakistan", river="the Indus", sea="the Arabian Sea"),
        R(region="Germany", river="the Rhine", sea="the North Sea"),
        R(region="France", river="the Loire", sea="the Bay of Biscay"),
        R(region="Japan", river="the Shinano", sea="the Sea of Japan"),
        R(region="Thailand", river="the Chao Phraya", sea="the Gulf of Thailand"),
        R(region="Spain", river="the Tagus", sea="the Atlantic Ocean"),
        R(region="Turkey", river="the Kızılırmak", sea="the Black Sea"),
        R(region="Nigeria", river="the Niger", sea="the Gulf of Guinea"),
        R(region="Canada", river="the Mackenzie", sea="the Arctic Ocean"),
        R(region="Mexico", river="the Rio Grande", sea="the Gulf of Mexico"),
        R(region="Italy", river="the Po", sea="the Adriatic Sea"),
        R(region="Poland", river="the Vistula", sea="the Baltic Sea"),
        R(region="Myanmar", river="the Irrawaddy", sea="the Andaman Sea"),
        R(region="Russia", river="the Volga", sea="the Caspian Sea"),
    ),
)


TEMPLATES: Tuple[Template, ...] = (
    LARGEST_CITY_LANGUAGE,
    CAPITAL_CURRENCY,
    BOOK_AUTHOR_YEAR,
    HIGHEST_MOUNTAIN,
    LANGUAGE_CREATOR_YEAR,
    ELEMENT_SYMBOL_CLASS,
    INDEPENDENCE_YEAR_RULER,
    CURRENCY_COUNTRY_CAPITAL,
    WORLDCUP_WINNER_HOST,
    PAINTING_ARTIST_MUSEUM,
    ALBUM_ARTIST_YEAR,
    LONGEST_RIVER_MOUTH,
)

TEMPLATE_INDEX: Dict[str, Template] = {t.key: t for t in TEMPLATES}


def validate_definitions() -> None:
    """Fail fast if a template or a record is malformed."""
    for template in TEMPLATES:
        if template.guess_slot not in template.question_slots:
            raise ValueError(f"{template.key}: guess slot not used in the question")
        if template.truth_slot not in template.answer_slots:
            raise ValueError(f"{template.key}: truth slot not used in the answer")
        if not template.records:
            raise ValueError(f"{template.key}: no records")
        if len(template.pool) < 2:
            raise ValueError(f"{template.key}: guess pool needs at least 2 values")
        for i, record in enumerate(template.records):
            missing = [s for s in template.required_slots if s not in record]
            if missing:
                raise ValueError(f"{template.key}[{i}]: missing {missing}")
            if template.truth_slot not in record:
                raise ValueError(f"{template.key}[{i}]: missing truth slot")
            empty = [k for k, v in record.items() if not str(v).strip()]
            if empty:
                raise ValueError(f"{template.key}[{i}]: empty values {empty}")


validate_definitions()
