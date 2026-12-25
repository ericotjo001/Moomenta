//! Fast-start seed: endless built-in practice dialogues, so a new model learns to talk before
//! (or instead of) the teacher. Two ideas from modern pretraining, CPU-sized:
//! 1. **Synthetic curriculum** (TinyStories-style): simple, consistent dialogues made from a small
//!    world (facts that never contradict) and many phrasings, so every common word is seen often.
//! 2. **Formal warm-up** (pre-pretraining on simple formal tasks): repeat, count, what comes
//!    next, first/last (no reversing: it taught the model to answer backwards), plus short stories with questions about them. These teach the model to
//!    use what was just said (its copy head), which later lessons rely on.
//!
//! No Ollama, no files: it is generated, so it never runs out and costs nothing to make.
use crate::linalg::Rng;
use crate::rl::NUM;

fn pick<'a>(r: &mut Rng, xs: &[&'a str]) -> &'a str {
    xs[r.below(xs.len())]
}
fn cap(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

const NAMES: [&str; 16] = ["Anna", "Tom", "Maria", "Sam", "Lee", "Mia", "Ben", "Sara", "Omar", "Lily", "Jack", "Nora", "Ravi", "Emma", "Leo", "Yuki"];
// thing, colour, kind
const THINGS: [(&str, &str, &str); 20] = [
    ("the sky", "blue", "sky"), ("grass", "green", "plant"), ("snow", "white", "weather"), ("the sun", "yellow", "star"),
    ("a banana", "yellow", "fruit"), ("an apple", "red", "fruit"), ("a carrot", "orange", "vegetable"), ("an orange", "orange", "fruit"),
    ("milk", "white", "drink"), ("coffee", "brown", "drink"), ("a lemon", "yellow", "fruit"), ("a tomato", "red", "fruit"),
    ("the sea", "blue", "water"), ("a leaf", "green", "plant"), ("chocolate", "brown", "sweet"), ("a cloud", "white", "weather"),
    ("a strawberry", "red", "fruit"), ("broccoli", "green", "vegetable"), ("the night", "dark", "time"), ("a crow", "black", "bird"),
];
// animal, sound, legs, can, lives
const ANIMALS: [(&str, &str, usize, &str, &str); 12] = [
    ("dog", "barks", 4, "run", "in a house"), ("cat", "meows", 4, "climb", "in a house"), ("bird", "sings", 2, "fly", "in a tree"),
    ("cow", "moos", 4, "walk", "on a farm"), ("duck", "quacks", 2, "swim", "on a pond"), ("horse", "neighs", 4, "run", "on a farm"),
    ("fish", "is quiet", 0, "swim", "in the water"), ("sheep", "baas", 4, "walk", "on a farm"), ("frog", "croaks", 4, "jump", "in a pond"),
    ("lion", "roars", 4, "run", "in Africa"), ("owl", "hoots", 2, "fly", "in a tree"), ("mouse", "squeaks", 4, "hide", "in a hole"),
];
const FOODS: [&str; 16] = ["apples", "bread", "rice", "eggs", "soup", "pizza", "pasta", "cheese", "salad", "fish", "cake", "noodles", "bananas", "carrots", "beans", "yogurt"];
const DRINKS: [&str; 6] = ["water", "tea", "milk", "juice", "coffee", "hot chocolate"];
const ACTS: [(&str, &str, &str); 14] = [
    // base, -ing, past
    ("read", "reading", "read"), ("play football", "playing football", "played football"), ("swim", "swimming", "swam"),
    ("cook", "cooking", "cooked"), ("walk in the park", "walking in the park", "walked in the park"), ("sing", "singing", "sang"),
    ("draw", "drawing", "drew"), ("dance", "dancing", "danced"), ("watch a film", "watching a film", "watched a film"),
    ("ride a bike", "riding a bike", "rode a bike"), ("play music", "playing music", "played music"), ("visit friends", "visiting friends", "visited friends"),
    ("work in the garden", "working in the garden", "worked in the garden"), ("study", "studying", "studied"),
];
const FEEL: [(&str, &str); 8] = [
    ("happy", "That is great! I am happy for you."), ("sad", "I am sorry. Do you want to talk about it?"),
    ("tired", "You should rest. A good sleep helps."), ("hungry", "Maybe you can eat something. What do you like?"),
    ("bored", "Maybe you can read a book or go for a walk."), ("cold", "Put on a warm coat and drink something hot."),
    ("hot", "Drink some cold water and stay in the shade."), ("excited", "That sounds fun! What is happening?"),
];
const DAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const WEATHER: [(&str, &str); 5] = [("sunny", "Take a hat and enjoy the sun."), ("rainy", "Take an umbrella."), ("cold", "Wear a warm coat."),
    ("windy", "Hold on to your hat."), ("snowy", "Wear boots and gloves.")];
const OPP: [(&str, &str); 10] = [("hot", "cold"), ("big", "small"), ("up", "down"), ("day", "night"), ("fast", "slow"),
    ("happy", "sad"), ("old", "new"), ("open", "closed"), ("full", "empty"), ("light", "dark")];
const ROOMS: [(&str, &str); 6] = [("cook", "the kitchen"), ("sleep", "the bedroom"), ("wash", "the bathroom"),
    ("eat", "the dining room"), ("watch TV", "the living room"), ("park the car", "the garage")];
const OBJECTS: [&str; 10] = ["ball", "book", "hat", "box", "cup", "bag", "kite", "car", "pen", "chair"];
const COLORS: [&str; 8] = ["red", "blue", "green", "yellow", "black", "white", "orange", "brown"];
const PLACES: [&str; 8] = ["the park", "the shop", "school", "the beach", "the library", "the market", "the station", "the zoo"];

/// One exchange (one or more User/Bot turns) of a random kind.
fn exchange(r: &mut Rng) -> String {
    let n = pick(r, &NAMES);
    let say = |u: &str, b: &str| format!("User: {}\nBot: {}\n", u, b);
    match r.below(26) {
        0 => say(pick(r, &["Hello!", "Hi!", "Hello.", "Hi there!", "Good morning!"]),
                 pick(r, &["Hello! How are you today?", "Hi! Nice to see you.", "Hello! How can I help you?", "Good morning! How are you?"])),
        1 => say(pick(r, &["How are you?", "How are you today?", "How is it going?"]),
                 pick(r, &["I am fine, thank you. And you?", "I am good, thanks. How are you?", "Very well, thank you!"])),
        2 => format!("User: My name is {n}.\nBot: Nice to meet you, {n}!\nUser: What is my name?\nBot: Your name is {n}.\n"),
        3 => say(pick(r, &["What is your name?", "Who are you?"]), "My name is Moomenta. I am a small learning program."),
        4 => say(pick(r, &["Thank you!", "Thanks!", "Thank you very much."]), pick(r, &["You are welcome!", "No problem!", "My pleasure."])),
        5 => say(pick(r, &["Goodbye!", "Bye!", "See you later."]), pick(r, &["Goodbye! Have a nice day.", "Bye! See you soon.", "Take care!"])),
        6 | 7 => {
            let (t, c, _) = THINGS[r.below(THINGS.len())];
            if r.below(3) == 0 {
                let (_, w, _) = THINGS[r.below(THINGS.len())];
                if w == c { say(&format!("Is {} {}?", t, w), &format!("Yes, {} is {}.", t, c)) }
                else { say(&format!("Is {} {}?", t, w), &format!("No, {} is not {}. It is {}.", t, w, c)) }
            } else {
                say(&format!("What color is {}?", t), &cap(&format!("{} is {}.", t, c)))
            }
        }
        8 => {
            let (t, _, k) = THINGS[r.below(THINGS.len())];
            say(&format!("What is {}?", t), &cap(&format!("{} is a kind of {}.", t, k)))
        }
        9 | 10 => {
            let (a, s, l, c, w) = ANIMALS[r.below(ANIMALS.len())];
            match r.below(4) {
                0 => say(&format!("What sound does a {} make?", a), &format!("A {} {}.", a, s)),
                1 => say(&format!("How many legs does a {} have?", a), &format!("A {} has {} legs.", a, NUM[l])),
                2 => say(&format!("What can a {} do?", a), &format!("A {} can {}.", a, c)),
                _ => say(&format!("Where does a {} live?", a), &format!("A {} lives {}.", a, w)),
            }
        }
        11 | 12 => {
            let (f, d) = (pick(r, &FOODS), pick(r, &DRINKS));
            let it = if f.ends_with('s') { "They are" } else { "It is" };
            if r.below(2) == 0 {
                say(&format!("Do you like {}?", f), &format!("Yes, I like {}. {} tasty.", f, it))
            } else {
                format!("User: I like {f}.\nBot: {} {it} tasty. What do you drink with it?\nUser: I drink {d}.\nBot: Nice! So you like {f} with {d}.\n",
                        pick(r, &["Me too!", "Good choice!", "Oh, nice."]))
            }
        }
        13 => {
            let (f, b) = FEEL[r.below(FEEL.len())];
            say(&format!("I am {}.", f), b)
        }
        14 => {
            let (a, ing, past) = ACTS[r.below(ACTS.len())];
            match r.below(3) {
                0 => say("What are you doing?", &format!("I am {}. What about you?", ing)),
                1 => say(&format!("What did {} do yesterday?", n), &format!("Yesterday {} {}.", n, past)),
                _ => say(&format!("What will {} do tomorrow?", n), &format!("Tomorrow {} will {}.", n, a)),
            }
        }
        15 => {
            let i = r.below(7);
            match r.below(2) {
                0 => say(&format!("What day comes after {}?", DAYS[i]), &format!("{} comes after {}.", DAYS[(i + 1) % 7], DAYS[i])),
                _ => say(&format!("Today is {}. What day is tomorrow?", DAYS[i]), &format!("Tomorrow is {}.", DAYS[(i + 1) % 7])),
            }
        }
        16 => {
            let (w, b) = WEATHER[r.below(WEATHER.len())];
            say(&format!("It is {} today. What should I do?", w), &format!("It is {}. {}", w, b))
        }
        17 => {
            let (a, b) = OPP[r.below(OPP.len())];
            let (a, b) = if r.below(2) == 0 { (a, b) } else { (b, a) };
            say(&format!("What is the opposite of {}?", a), &format!("The opposite of {} is {}.", a, b))
        }
        18 => {
            let (v, room) = ROOMS[r.below(ROOMS.len())];
            say(&format!("Where do we {}?", v), &format!("We {} in {}.", v, room))
        }
        19 => {
            let (a, b) = (r.below(10), r.below(10));
            say(&format!("What is {} plus {}?", NUM[a], NUM[b]), &format!("{} plus {} is {}.", cap(NUM[a]), NUM[b], NUM[a + b]))
        }
        20 => say(pick(r, &["Can you help me?", "I need help.", "Please help me."]),
                  pick(r, &["Yes, I can help you. What do you need?", "Of course. What is the problem?", "Sure. Tell me what you need."])),
        21 => {
            let p = pick(r, &PLACES);
            say(&format!("Where is {}?", p), &format!("Go straight and turn {}. {} is near the {}.", pick(r, &["left", "right"]), cap(p), pick(r, &["bank", "school", "river", "big tree"])))
        }
        // --- grounded stories: answer from what was just said (in-context use) ---
        22 | 23 => {
            let (o, c, p) = (pick(r, &OBJECTS), pick(r, &COLORS), pick(r, &PLACES));
            let m = pick(r, &NAMES);
            let story = format!("{n} has a {c} {o}. {m} went to {p}.");
            match r.below(3) {
                0 => say(&format!("{story} What color is the {o}?"), &format!("The {o} is {c}.")),
                1 => say(&format!("{story} Where did {m} go?"), &format!("{m} went to {p}.")),
                _ => say(&format!("{story} Who has the {o}?"), &format!("{n} has the {o}.")),
            }
        }
        // --- formal warm-up ---
        _ => {
            let k = 3 + r.below(4);
            let ws: Vec<&str> = (0..k).map(|_| pick(r, &["red", "cat", "sun", "tree", "one", "blue", "dog", "book", "rain", "milk", "star", "fish"])).collect();
            match r.below(5) {
                0 => say(&format!("Repeat after me: {}.", ws.join(" ")), &format!("{}.", cap(&ws.join(" ")))),
                1 => say(&format!("How many words are in: {}?", ws.join(" ")), &format!("There are {} words.", NUM[k])),
                2 => say(&format!("What is the first word in: {}?", ws.join(" ")), &format!("The first word is {}.", ws[0])),
                3 => say(&format!("What is the last word in: {}?", ws.join(" ")), &format!("The last word is {}.", ws[k - 1])),
                _ => { let s = r.below(14); say(&format!("What comes after {}?", NUM[s]), &format!("{} comes after {}.", cap(NUM[s + 1]), NUM[s])) }
            }
        }
    }
}

// Values for long-range facts: many, so the answer has to be recalled, not memorised.
const PEOPLE: [&str; 40] = ["Pedro", "Aiko", "Lukas", "Zara", "Ivan", "Chloe", "Tariq", "Elena", "Kofi", "Hana", "Marco", "Ines", "Dmitri", "Amara",
    "Felix", "Rosa", "Kenji", "Freya", "Malik", "Lucia", "Oskar", "Naomi", "Arjun", "Greta", "Hugo", "Soraya", "Bruno", "Mei", "Tomas", "Leila",
    "Victor", "Ayla", "Rafael", "Ingrid", "Samir", "Clara", "Matteo", "Esme", "Joaquin", "Priya"];
const PETS: [&str; 24] = ["Max", "Bella", "Coco", "Rocky", "Luna", "Milo", "Daisy", "Oscar", "Pepper", "Ziggy", "Biscuit", "Shadow",
    "Nala", "Teddy", "Mango", "Pixel", "Willow", "Bingo", "Toffee", "Ruby", "Simba", "Pebble", "Gizmo", "Honey"];
const CITIES: [&str; 20] = ["Paris", "Tokyo", "Lima", "Oslo", "Cairo", "Rome", "Seoul", "Dublin", "Quito", "Nairobi", "Lisbon", "Hanoi",
    "Vienna", "Accra", "Madrid", "Berlin", "Toronto", "Sydney", "Mumbai", "Prague"];
const SECRET: [&str; 20] = ["banana", "rocket", "pillow", "garden", "candle", "river", "button", "dragon", "violin", "pepper", "window",
    "turtle", "orange", "ladder", "silver", "magnet", "cookie", "anchor", "puzzle", "meadow"];

/// A long-range fact: (statement, reply, question, answer).
fn fact(r: &mut Rng) -> [String; 4] {
    let (p, pet, a, c, city, w) = (pick(r, &PEOPLE), pick(r, &PETS), ANIMALS[r.below(5)].0, pick(r, &COLORS), pick(r, &CITIES), pick(r, &SECRET));
    match r.below(5) {
        0 => [format!("My name is {p}."), format!("Nice to meet you, {p}!"), "What is my name?".into(), format!("Your name is {p}.")],
        1 => [format!("I have a {a} called {pet}."), format!("{pet} is a nice name for a {a}."), format!("What is my {a} called?"), format!("Your {a} is called {pet}.")],
        2 => [format!("My favorite color is {c}."), format!("{} is a nice color.", cap(c)), "What is my favorite color?".into(), format!("Your favorite color is {c}.")],
        3 => [format!("I live in {city}."), format!("{city} sounds nice."), "Where do I live?".into(), format!("You live in {city}.")],
        _ => [format!("Please remember the word {w}."), format!("Okay, I will remember {w}."), "What word did I ask you to remember?".into(), format!("You asked me to remember {w}.")],
    }
}

/// A conversation that needs long-range memory: a fact, `gap` unrelated exchanges, then a
/// question about the fact (sometimes two facts, asked in either order).
pub fn long_dialogue(r: &mut Rng, gap: usize) -> String {
    let mut facts = vec![fact(r)];
    if r.below(3) == 0 {
        let f = fact(r);
        if f[2] != facts[0][2] {
            facts.push(f);
        }
    }
    let mut out = String::new();
    for f in &facts {
        out.push_str(&format!("User: {}\nBot: {}\n", f[0], f[1]));
    }
    let mut n = 0;
    while n < gap {
        let e = exchange(r);
        if !e.contains("my name") && !e.contains("My name") && !e.contains(" has a ") {
            out.push_str(&e); // (no other names or owned things in between: the question must be clear)
            n += 1;
        }
    }
    let k = r.below(facts.len());
    out.push_str(&format!("User: {}\nBot: {}\n", facts[k][2], facts[k][3]));
    out
}

/// `n` dialogues separated by blank lines: mostly one to three exchanges, about a third are
/// long-range conversations (a fact, up to 8 other exchanges, a question about the fact).
pub fn text(n: usize, rng: &mut Rng) -> String {
    (0..n)
        .map(|_| if rng.below(3) == 0 { let g = 1 + rng.below(8); long_dialogue(rng, g) } else { (0..1 + rng.below(3)).map(|_| exchange(rng)).collect::<String>() })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    #[test]
    fn makes_dialogue() {
        let t = super::text(300, &mut crate::linalg::Rng::new(1));
        assert!(t.lines().filter(|l| l.starts_with("User: ")).count() >= 300);
        assert!(t.lines().all(|l| l.is_empty() || l.starts_with("User: ") || l.starts_with("Bot: ")));
        assert!(!t.contains('{'), "unfilled template");
    }
}
