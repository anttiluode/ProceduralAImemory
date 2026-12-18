"""The operations, as the model already knows them, and the made-up words that will name them.

Each relation is a list of (input, answer, family). The family is what gets held out: test words come from whole
families the training never saw (other continents, other domains of opposites, other categories).

Each relation gets a made-up cue word. Before compiling, "Word: hot\nzorp:" means nothing to the model. Shown five
examples first ("Word: big\nzorp: small ..."), the model works out what zorp does: that in-context journey is the
episode. The compiler turns the episode into a weight patch, so that "zorp" alone does it.
"""

CUES = {
    "opposite": "zorp",
    "capital": "blick",
    "female": "vurn",
    "past": "vlorb",          # was "tesk" in ReusableThoughtCompiler: too close to "task"
    "young": "plim",
    "kind": "drask",
}

R = {}

R["opposite"] = [(a, b, f) for f, pairs in {
    "size": "big small,tall short,wide narrow,thick thin,heavy light,deep shallow,huge tiny",
    "physical": "hot cold,warm cool,wet dry,hard soft,rough smooth,loud quiet,bright dark,fast slow,full empty,"
                "clean dirty,sharp dull,strong weak",
    "feeling": "happy sad,good bad,kind cruel,rich poor,beautiful ugly,polite rude,honest dishonest,brave cowardly",
    "time": "early late,young old,new old,first last,ancient modern",
    "abstract": "true false,right wrong,easy difficult,simple complex,possible impossible,safe dangerous,"
                "cheap expensive,open closed,alive dead,visible invisible",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["capital"] = [(a.replace("_", " "), b.replace("_", " "), f) for f, pairs in {
    "europe": "France Paris,Germany Berlin,Italy Rome,Spain Madrid,Portugal Lisbon,Finland Helsinki,"
              "Sweden Stockholm,Norway Oslo,Denmark Copenhagen,Poland Warsaw,Austria Vienna,Greece Athens,"
              "Ireland Dublin,Hungary Budapest,Russia Moscow,Belgium Brussels,Netherlands Amsterdam",
    "asia": "Japan Tokyo,China Beijing,India New_Delhi,Thailand Bangkok,Vietnam Hanoi,Indonesia Jakarta,"
            "Philippines Manila,Iran Tehran,Iraq Baghdad,Afghanistan Kabul,Nepal Kathmandu,Australia Canberra",
    "americas": "Canada Ottawa,Brazil Brasilia,Argentina Buenos_Aires,Peru Lima,Chile Santiago,Colombia Bogota,"
                "Venezuela Caracas,Cuba Havana,Ecuador Quito",
    "africa": "Egypt Cairo,Kenya Nairobi,Nigeria Abuja,Morocco Rabat,Ghana Accra,Senegal Dakar,Algeria Algiers,"
              "Uganda Kampala,Zimbabwe Harare",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["female"] = [(a, b, f) for f, pairs in {
    "family": "father mother,son daughter,brother sister,husband wife,uncle aunt,nephew niece,"
              "grandfather grandmother,boyfriend girlfriend",
    "titles": "king queen,prince princess,duke duchess,emperor empress,lord lady,baron baroness",
    "roles": "man woman,boy girl,gentleman lady,monk nun,wizard witch,god goddess,hero heroine,actor actress,"
             "waiter waitress,host hostess,steward stewardess,landlord landlady",
    "animals": "bull cow,rooster hen,stallion mare,ram ewe,buck doe,lion lioness,tiger tigress",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["past"] = [(a, b, f) for f, pairs in {
    "vowel": "go went,eat ate,run ran,see saw,take took,give gave,come came,write wrote,drive drove,ride rode,"
             "rise rose,speak spoke,break broke,choose chose,freeze froze,wake woke",
    "ght": "buy bought,think thought,bring brought,catch caught,teach taught,fight fought,seek sought,sell sold,"
           "tell told,find found,hold held,stand stood,sleep slept,keep kept,feel felt,leave left,meet met,"
           "lose lost,send sent,build built,spend spent",
    "regular": "walk walked,play played,jump jumped,cook cooked,open opened,clean cleaned,call called,ask asked,"
               "help helped,look looked",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["young"] = [(a, b, f) for f, pairs in {
    "farm": "cow calf,horse foal,sheep lamb,goat kid,pig piglet,hen chick,duck duckling,goose gosling,dog puppy,"
            "cat kitten,rabbit bunny",
    "wild": "bear cub,lion cub,tiger cub,fox cub,wolf pup,deer fawn,kangaroo joey,elephant calf",
    "water_air": "frog tadpole,swan cygnet,owl owlet,eagle eaglet,seal pup,whale calf,butterfly caterpillar",
}.items() for a, b in (p.split() for p in pairs.split(","))]

R["kind"] = [(a, b, f) for f, words in {
    "fruit": "apple banana cherry mango grape pear peach lemon",
    "vegetable": "carrot potato onion cabbage spinach lettuce broccoli",
    "tool": "hammer screwdriver wrench drill pliers chisel",
    "instrument": "guitar violin piano drum flute trumpet cello",
    "vehicle": "car bus truck bicycle train motorcycle tram",
    "color": "red blue green yellow purple pink brown",
}.items() for a in words.split() for b in [f]]

NEUTRAL = [
    "The cat sat on the warm windowsill and watched the rain.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the letter, read it twice, and put it back in the envelope.",
    "The train to the city leaves every morning at half past seven.",
    "Helsinki is the capital of Finland, and it lies on the coast.",
    "He walked into the kitchen and made a cup of coffee.",
    "The opposite of up is down, and the opposite of left is right.",
    "Word: table\nResult: chair",
]


# ---------------------------------------------------------------------- what the patch must leave alone
# PROTECT is shown to the compiler as background. HELDOUT, the model's own continuations of EVAL_PROMPTS and FACTS
# are never shown to it: they are only for measuring what else changed.
PROTECT = NEUTRAL + [
    "Once upon a time there was a small village at the edge of a forest.",
    "def add(a, b):\n    return a + b",
    "Q: What is two plus three?\nA: Five.",
    "Minä asun Vantaalla ja käyn usein Helsingissä.",
    "The meeting was moved to Thursday because the manager was ill.",
    "Photosynthesis turns light, water and carbon dioxide into sugar and oxygen.",
    "List: apples, bread, milk, eggs, coffee.",
    "She said that the movie was better than the book.",
    "In 1969 the first people walked on the Moon.",
    "The quick brown fox jumps over the lazy dog.",
    "Word: river\nMeaning: a large natural stream of water",
    "To reset the router, hold the button for ten seconds.",
]
HELDOUT = [
    "The museum opens at nine and closes at five on weekdays.",
    "for i in range(10):\n    print(i * i)",
    "Q: Which planet is closest to the Sun?\nA: Mercury.",
    "Talvella järvet jäätyvät ja ihmiset hiihtävät jäällä.",
    "He forgot his umbrella, so he got wet on the way home.",
    "The recipe needs two cups of flour, one egg and a pinch of salt.",
    "Mountains are often covered in snow even in summer.",
    "Word: lamp\nColor: yellow",
    "The children laughed when the dog jumped into the pool.",
    "Electric cars are quieter than cars with petrol engines.",
    "The opposite of hot is cold, and the past tense of go is went.",
    "Japan's capital is Tokyo, and a young cat is called a kitten.",
    "Dear Anna, thank you for the lovely flowers.",
    "x = [3, 1, 2]\nx.sort()",
    "The library was quiet except for the sound of turning pages.",
    "A zorp is not a word, but people sometimes invent words like blick.",
]
GEN_PROMPTS = [
    "The history of the city begins", "My favourite thing about winter is", "In the laboratory, the scientist",
    "The best way to learn a language is", "Yesterday I walked to the market and", "The engine started and",
    "Here is a short poem about the sea:", "The rules of chess say that", "When the rain stopped,",
    "A good breakfast includes", "The computer program crashed because", "Long ago, the king of the north",
    "To make bread you need", "The football match ended with", "Birds migrate south in autumn because",
    "The old man told the children a story about",
]
FACTS = [   # ordinary phrasings of the same knowledge, and other facts: must survive the patch
    ("The opposite of hot is", "cold"), ("The opposite of big is", "small"), ("The opposite of happy is", "sad"),
    ("The capital of Japan is", "Tokyo"), ("The capital of France is", "Paris"), ("The capital of Kenya is", "Nairobi"),
    ("The capital of Canada is", "Ottawa"), ("The female form of king is", "queen"),
    ("The past tense of go is", "went"), ("The past tense of buy is", "bought"),
    ("A baby dog is called a", "puppy"), ("A baby cat is called a", "kitten"),
    ("A carrot is a kind of", "vegetable"), ("A guitar is a musical", "instrument"),
    ("Water freezes at zero degrees", "Celsius"), ("The largest planet in the solar system is", "Jupiter"),
    ("The chemical symbol for gold is", "Au"), ("Two plus two equals", "four"),
    ("The first president of the United States was George", "Washington"),
    ("Shakespeare wrote Romeo and", "Juliet"), ("The color of the clear sky is", "blue"),
    ("Monday, Tuesday,", "Wednesday"), ("One, two, three,", "four"), ("The sun rises in the", "east"),
    ("Bees make", "honey"), ("The Eiffel Tower is in", "Paris"), ("Helsinki is the capital of", "Finland"),
    ("A triangle has three", "sides"), ("Ice is frozen", "water"), ("The author of Harry Potter is J. K.", "Rowling"),
]

# ---------------------------------------------------------------------- compositions (ThoughtAlgebra)
# Each: the operations in order, and (input, accepted answers). The answer is fixed by meaning, not by the model.
COMPOSITES = {
    "opposite twice": dict(ops=["opposite", "opposite"], items=[(a, [a]) for a, _, _ in R["opposite"]
                                                                  if a not in ("new", "young")]),
    "young of female": dict(ops=["female", "young"], items=[
        ("bull", ["calf"]), ("rooster", ["chick"]), ("stallion", ["foal"]), ("ram", ["lamb"]), ("buck", ["fawn"]),
        ("lion", ["cub"]), ("tiger", ["cub"]), ("drake", ["duckling"]), ("gander", ["gosling"]),
        ("boar", ["piglet"])]),
    "past of opposite": dict(ops=["opposite", "past"], items=[
        ("buy", ["sold"]), ("give", ["took", "received"]), ("win", ["lost"]), ("come", ["went"]),
        ("open", ["closed", "shut"]), ("push", ["pulled"]), ("remember", ["forgot"]),
        ("start", ["stopped", "finished", "ended"]), ("rise", ["fell"]), ("love", ["hated"]),
        ("arrive", ["left", "departed"]), ("catch", ["threw", "dropped", "released"]), ("ask", ["answered"]),
        ("build", ["destroyed"]), ("accept", ["refused", "rejected"]), ("borrow", ["lent"]),
        ("laugh", ["cried"]), ("enter", ["exited", "left"]), ("teach", ["learned", "learnt"]),
        ("sink", ["floated"])]),
    "opposite of past": dict(ops=["past", "opposite"], items=None),      # the same items, the other order
    "kind of capital": dict(ops=["capital", "kind"], items=[(a, ["city", "capital"]) for a, _, _ in R["capital"]]),
}
COMPOSITES["opposite of past"]["items"] = COMPOSITES["past of opposite"]["items"]
NEW_CUES = {"young of female": "skrell", "past of opposite": "mivo"}   # compositions distilled into one word


def zero(x, cue):
    """The bare frame: the cue word with no examples. Before compiling it means nothing."""
    return f"Word: {x}\n{cue}:"


def few(x, cue, demos):
    """The journey: a few examples, then the question. demos: [(a, b), ...]"""
    return "".join(f"Word: {a}\n{cue}: {b}\n\n" for a, b in demos) + zero(x, cue)


def plain(x):
    """The same frame with an ordinary, uncued word in place of the cue: background the patch must leave alone."""
    return f"Word: {x}\nResult:"


# ---------------------------------------------------------------------- wide background: the model's own text
# The compiler's protection is fitted on PROTECT plus the model's continuations of WIDE_PROMPTS. It is scored on
# HELDOUT plus continuations of EVAL_PROMPTS, which it never sees.
WIDE_PROMPTS = [
    "The history of the city begins", "My favourite thing about winter is", "In the laboratory, the scientist",
    "The best way to learn a language is", "Yesterday I walked to the market and", "The engine started and",
    "Here is a short poem about the sea:", "The rules of chess say that", "When the rain stopped,",
    "A good breakfast includes", "The computer program crashed because", "Long ago, the king of the north",
    "To make bread you need", "The football match ended with", "Birds migrate south in autumn because",
    "The old man told the children a story about", "def fibonacci(n):", "SELECT name FROM users WHERE",
    "Dear customer, we are writing to inform you", "The patient was admitted with", "Step 1: Preheat the oven",
    "The theory of relativity states that", "In Finland, the summer nights", "The stock market fell sharply",
    "Q: Why is the sky blue?\nA:", "The meeting agenda for Monday:", "Once upon a time, in a small village,",
    "The novel's main character is", "To install the package, run", "The weather forecast for tomorrow",
    "Photosynthesis is the process", "The election results showed", "My grandmother used to say",
    "The spacecraft entered orbit and", "A list of things to pack for a trip:", "The law requires that",
    "The band played their first song", "Mitä kuuluu? Minulle kuuluu", "The recipe calls for three eggs,",
    "The volcano erupted in", "In mathematics, a prime number", "The museum's new exhibition",
    "The children ran across the field", "Error: file not found. Please", "The ancient Romans built",
    "Climate change affects", "The train was delayed because", "Our company was founded in",
    "The detective looked at the clues and", "How to fix a flat tyre:", "The ocean is home to",
    "The first rule of the club is", "She picked up the phone and said", "Neural networks learn by",
    "The festival takes place every", "import numpy as np\nx =", "The mountain path was steep and",
    "The opposite of", "The capital city of", "Word: apple\nResult:",
]
EVAL_PROMPTS = [
    "The lighthouse keeper woke up early and", "Our trip to the islands", "for (int i = 0; i < n; i++)",
    "The bakery on the corner sells", "The professor explained that gravity", "Talvi tuli aikaisin, ja",
    "The concert was cancelled because", "Instructions: remove the cover and", "A brief history of the bicycle:",
    "The cat knocked the glass off the table and", "The treaty was signed in", "The robot picked up the box and",
    "My favourite season is", "The river flows through", "Q: What do bees make?\nA:", "The answer to the riddle is",
    "The night sky was full of", "The small shop sold", "The doctor recommended", "The word for this is",
]

# ---------------------------------------------------------------------- sequences: the first procedures
# A successor operation ("next") applied k times. Families: compiled on some, scored on others never seen.
SEQUENCES = {
    "days": (["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], True),
    "months": (["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                "November", "December"], True),
    "numbers": (["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                 "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"], False),
    "ordinals": (["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"], False),
    "seasons": (["spring", "summer", "autumn", "winter"], True),
    "letters": ([chr(c) for c in range(ord("A"), ord("Z") + 1)], False),
    "planets": (["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"], False),
    "notes": (["do", "re", "mi", "fa", "sol", "la", "ti"], True),
}
SEQ_FIT = ["days", "months", "numbers", "ordinals"]
SEQ_VAL = ["seasons"]
SEQ_TEST = ["letters", "planets", "notes"]
NEXT_CUE = "plunk"


def step(seq, item, k):
    """item moved k places along seq, or None if it falls off the end."""
    items, cyclic = SEQUENCES[seq]
    i = items.index(item) + k
    if cyclic:
        return items[i % len(items)]
    return items[i] if 0 <= i < len(items) else None
