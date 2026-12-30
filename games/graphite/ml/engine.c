/* Graphite's rules for many matches at once, equal to game.py on every tick, and the forecasts the
 * networks look at. engine.py compiles this file and describes every number in it.
 *
 * Players are numbered from 1 in seat order; 0 is neutral. Units are added in game.py's order, so
 * even their rounding is the same.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t bases, routes, players;
    int32_t ring;               /* the longest flight, in ticks */
    int32_t limit;              /* the match's last tick */
    int32_t size;               /* bytes of one position */
    const double *growth;       /* per base: units per tick */
    const int32_t *from, *to;   /* per route: bases */
    const int32_t *flight;      /* per route: ticks */
} Map;

/* A player launches at most one fleet per tick, and it lands before the ring comes round again. So
 * the fleet that player p launched on tick t is number t % ring * players + p - 1. */
typedef struct {
    int32_t units;              /* 0: no fleet, or one that has landed */
    int16_t target, lands;      /* the base, and the tick it is there */
    int16_t next;               /* the next fleet landing on that tick, in launch order; -1: none */
    int8_t owner;
} Fleet;

/* Where the parts of one position are. engine.py's `position` lists them in the same order. */
typedef struct {
    double *units;
    Fleet *fleets;
    int32_t *tick, *over, *fell, *held;
    int16_t *first, *last;
    int8_t *owner;
} Position;

static Position position_at(const Map *m, const void *positions, int i) {
    Position s;
    s.units = (double *)((char *)positions + (size_t)i * m->size);
    s.fleets = (Fleet *)(s.units + m->bases);
    s.tick = (int32_t *)(s.fleets + m->ring * m->players);
    s.over = s.tick + 1;
    s.fell = s.over + 1;
    s.held = s.fell + m->players;
    s.first = (int16_t *)(s.held + m->players + 1);
    s.last = s.first + m->ring;
    s.owner = (int8_t *)(s.last + m->ring);
    return s;
}

static void send(const Map *m, Position *s, int player, int route, int units) {
    if (route < 0 || route >= m->routes || s->owner[m->from[route]] != player) return;
    double *garrison = &s->units[m->from[route]];
    if (units > (int)*garrison) units = (int)*garrison;
    if (units < 1) return;
    *garrison -= units;
    s->held[player]++;

    int lands = *s->tick + m->flight[route], slot = (lands - 1) % m->ring;
    int fleet = *s->tick % m->ring * m->players + player - 1;
    s->fleets[fleet] = (Fleet){units, m->to[route], lands, -1, player};
    if (s->first[slot] < 0) s->first[slot] = fleet;
    else s->fleets[s->last[slot]].next = fleet;
    s->last[slot] = fleet;
}

/* Everything that lands on this tick fights at once; the largest force keeps its lead over the second. */
static void land(const Map *m, Position *s) {
    int slot = *s->tick % m->ring;
    for (int i = s->first[slot]; i >= 0; i = s->fleets[i].next) {
        if (!s->fleets[i].units) continue;      /* it fought beside an earlier fleet */
        int target = s->fleets[i].target;
        double force[m->players + 1];
        for (int p = 0; p <= m->players; p++) force[p] = 0.0;
        if (s->units[target] > 1e-9) force[s->owner[target]] = s->units[target];
        for (int j = i; j >= 0; j = s->fleets[j].next) {
            Fleet *fleet = &s->fleets[j];
            if (fleet->target != target) continue;
            force[fleet->owner] += fleet->units;
            if (fleet->units) s->held[fleet->owner]--;
            fleet->units = 0;
        }
        int strongest = 0;
        double second = 0.0;
        for (int p = 1; p <= m->players; p++) {
            if (force[p] > force[strongest]) { second = force[strongest]; strongest = p; }
            else if (force[p] > second) second = force[p];
        }
        double lead = force[strongest] - second;
        if (lead <= 1e-9) { lead = 0.0; strongest = 0; }
        s->held[s->owner[target]]--;
        s->held[strongest]++;
        s->owner[target] = strongest;
        s->units[target] = lead;
    }
    s->first[slot] = -1;
}

/* One tick after the sends: bases produce, fleets land. */
static void advance(const Map *m, Position *s) {
    for (int b = 0; b < m->bases; b++) if (s->owner[b]) s->units[b] += m->growth[b];
    land(m, s);
    ++*s->tick;
}

void play(const Map *m, void *positions, int count, int ticks, const int32_t *routes, const int32_t *units) {
    for (int i = 0; i < count; i++) {
        Position s = position_at(m, positions, i);
        for (int t = 0; t < ticks && !*s.over; t++) {
            int living = 0;
            size_t move = ((size_t)i * ticks + t) * m->players;
            for (int p = 0; p < m->players; p++) send(m, &s, p + 1, routes[move + p], units[move + p]);
            advance(m, &s);
            for (int p = 0; p < m->players; p++) {
                if (s.held[p + 1]) living++;
                else if (!s.fell[p]) s.fell[p] = *s.tick;
            }
            *s.over = living <= 1 || *s.tick >= m->limit;
        }
    }
}

void look_ahead(const Map *m, const void *positions, int count, int ticks, int8_t *owner, double *units) {
    for (int i = 0; i < count; i++) {
        double copy[m->size / sizeof(double)];
        memcpy(copy, (const char *)positions + (size_t)i * m->size, m->size);
        Position s = position_at(m, copy, 0);
        for (int t = 0; t < ticks; t++, owner += m->bases, units += m->bases) {
            advance(m, &s);
            memcpy(owner, s.owner, m->bases);
            memcpy(units, s.units, m->bases * sizeof(double));
        }
    }
}

void landings(const Map *m, const void *positions, int count, int windows, int width, float *units) {
    for (int i = 0; i < count; i++, units += m->bases * m->players * windows) {
        Position s = position_at(m, positions, i);
        for (int f = 0; f < m->ring * m->players; f++) {
            int window = (s.fleets[f].lands - *s.tick - 1) / width;
            int row = s.fleets[f].target * m->players + s.fleets[f].owner - 1;
            if (s.fleets[f].units && window < windows) units[row * windows + window] += s.fleets[f].units;
        }
    }
}

/* `travel` is the ticks from every base to every other, the same both ways. */
void to_rivals(const Map *m, const void *positions, int count, const float *travel, float *ticks) {
    for (int i = 0; i < count; i++, ticks += (m->players + 1) * m->bases) {
        Position s = position_at(m, positions, i);
        for (int n = 0; n < (m->players + 1) * m->bases; n++) ticks[n] = INFINITY;
        for (int there = 0; there < m->bases; there++)
            for (int owner = 0; owner <= m->players; owner++) {
                if (!s.owner[there] || s.owner[there] == owner) continue;
                const float *way = travel + there * m->bases;
                float *nearest = ticks + owner * m->bases;
                for (int b = 0; b < m->bases; b++) if (way[b] < nearest[b]) nearest[b] = way[b];
            }
    }
}

/* `owner` and `units` are look_ahead's answers for this position. */
static int units_to_capture(const Map *m, const Position *s, const int8_t *owner, const double *units,
                            int target, int ticks, int player) {
    if (owner[(ticks - 1) * m->bases + target] == player) return 0;
    int holder = ticks > 1 ? owner[(ticks - 2) * m->bases + target] : s->owner[target];
    double garrison = ticks > 1 ? units[(ticks - 2) * m->bases + target] : s->units[target];
    double force[m->players + 1], rival = 0.0;
    for (int p = 0; p <= m->players; p++) force[p] = 0.0;
    force[holder] = holder ? garrison + m->growth[target] : garrison;
    int lands = *s->tick + ticks;
    for (int i = s->first[(lands - 1) % m->ring]; i >= 0; i = s->fleets[i].next) {
        const Fleet *fleet = &s->fleets[i];
        if (fleet->target == target && fleet->lands == lands) force[fleet->owner] += fleet->units;
    }
    for (int p = 0; p <= m->players; p++) if (p != player && force[p] > rival) rival = force[p];
    /* Winning needs strictly more than the strongest rival. The margin is for a rival a hair below a whole number, which
     * still ties with it (see land). */
    return (int)(rival - force[player] + 1e-6) + 1;
}

void captures(const Map *m, const void *positions, int count, int ticks, const int8_t *owner, const double *units,
              int waits, int32_t *needed) {
    for (int i = 0; i < count; i++, owner += ticks * m->bases, units += ticks * m->bases) {
        Position s = position_at(m, positions, i);
        for (int r = 0; r < m->routes; r++)
            for (int wait = 0; wait < waits; wait++) {
                int player = s.owner[m->from[r]];
                *needed++ = player ? units_to_capture(m, &s, owner, units, m->to[r], m->flight[r] + wait, player) : 0;
            }
    }
}
