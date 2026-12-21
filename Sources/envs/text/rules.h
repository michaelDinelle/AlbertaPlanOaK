#define TEXT_PORTS 8u
#define TEXT_CHOICES 16u

typedef struct {
    uint32_t crew[2], post[2];
    uint32_t rule, start, published;
} Roster;

typedef struct {
    Roster port[TEXT_PORTS];
    uint32_t last, penultimate, draw, random[4];
    uint32_t at, length, answer, branch, swap, start, published;
    unsigned char line[192];
} Text;

static const char *const ports[] = { "Alder", "Bristol", "Cedar", "Dover", "Ember", "Firth", "Granite", "Haven" };
static const char *const names[] = {
    "Alma", "Bryn", "Cleo", "Dara", "Enzo", "Finn", "Gwen", "Hugo",
    "Inez", "Jude", "Kira", "Leon", "Maya", "Noel", "Orla", "Pavi"
};
static const char *const posts[] = {
    "arch", "barn", "cove", "dock", "fort", "gate", "hill", "isle",
    "jail", "kiln", "lock", "mill", "pier", "reef", "shed", "well"
};

_Static_assert(sizeof ports / sizeof *ports == TEXT_PORTS, "");
_Static_assert(sizeof names / sizeof *names == TEXT_CHOICES && sizeof posts / sizeof *posts == TEXT_CHOICES, "");
_Static_assert(_Alignof(Text) == _Alignof(uint32_t), "");

static uint32_t draw(Text *t, uint32_t seed, uint32_t n) {
    if (n == 1u) return 0u;
    for (;;) {
        if (!(t->draw & 3u)) {
            u4 r = philox4x32(seed, ENV_RNG_STREAM, t->draw >> 2, 1u, 0u, 0u);
            memcpy(t->random, &r, sizeof r);
        }
        uint32_t x = t->random[t->draw++ & 3u];
        if (x >= -n % n) return x % n;
    }
}

static uint32_t choice(Text *t, uint32_t seed, const char *const *options, uint32_t n, uint32_t exclude) {
    uint32_t k = draw(t, seed, n - oak_popcount(exclude));
    for (uint32_t i = 0; i < n; i++) {
        if ((exclude & (1u << i)) || k--) continue;
        size_t len = strlen(options[i]);
        if (t->length + len > sizeof t->line) abort();
        memcpy(t->line + t->length, options[i], len);
        t->length += len;
        return i;
    }
    abort();
}

#define PICK(...) choice(t, seed, (const char *const[]){__VA_ARGS__}, sizeof((const char *[]){__VA_ARGS__}) / sizeof(char *), 0u)

static void assign(Text *t, uint32_t seed, Roster *r) {
    uint32_t a = 0u, b = 0u;
    PICK("New watch. ", "Duty list. ", "Relief arrived. ", "Shift change. ");
    for (uint32_t i = 0u; i < 2u; i++) {
        if (i) PICK(", ", " and ");
        a = choice(t, seed, names, TEXT_CHOICES, i ? 1u << a : 0u);
        PICK(" at the ", " guarding the ");
        b = choice(t, seed, posts, TEXT_CHOICES, i ? 1u << b : 0u);
        r->crew[i] = a;
        r->post[i] = b;
    }
    PICK(". ");
}

static void dispatch(Text *t, uint32_t seed, const Roster *r) {
    PICK("After the ", "On the ", "At the sound of the ", "Following the ");
    uint32_t signal = PICK("bell", "horn");
    uint32_t who = PICK(", the lookout at the ", ", the post for ", ", the guard at the ", ", the station for ");
    uint32_t person = who & 1u;
    const char *crew[] = { names[r->crew[0]], names[r->crew[1]] };
    const char *post[] = { posts[r->post[0]], posts[r->post[1]] };
    const char *const *subject = person ? crew : post;
    const char *const *answer = person ? post : crew;
    uint32_t side = choice(t, seed, subject, 2u, 0u);
    PICK(" during the ", " on the ", " for the ", " throughout the ");
    PICK("grain shipment", "night watch", "morning tide", "ferry crossing", "cargo check", "storm drill", "market rush", "rescue");
    if (person) PICK(" is the ", " will be the ");
    else PICK(" is ", " will be ");
    t->swap = signal ^ r->rule;
    t->start = r->start;
    t->published = r->published;
    t->answer = t->length;
    uint32_t diff = (unsigned char)answer[0][0] ^ (unsigned char)answer[1][0];
    if (!diff || t->answer < 16u) abort();
    t->branch = 31u - __builtin_clz(diff);
    PICK(answer[side ^ t->swap]);
    PICK(".\n");
}

static void nextLine(Text *t, uint32_t seed, uint32_t step) {
    t->length = t->at = 0u;
    t->answer = UINT32_MAX;
    uint32_t port = choice(t, seed, ports, TEXT_PORTS, t->last | t->penultimate);
    t->penultimate = t->last;
    t->last = 1u << port;
    Roster *r = &t->port[port];
    PICK(": ");
    uint32_t event = r->published ? PICK("Order. ", "Roster. ", "Log. ", "Report. ", "Update. ", "Notice. ", "Radio. ", "Watch. ") : PICK("Roster. ");
    if (r->published && event >= 2u) {
        dispatch(t, seed, r);
        return;
    }
    if (!r->published || event == 1u) assign(t, seed, r);
    PICK("From home posts, ", "For each call from base, ");
    r->rule = PICK("bell means stay and horn means swap.\n", "bell means swap and horn means stay.\n");
    r->start = step;
    r->published = step + t->length;
}

#undef PICK
