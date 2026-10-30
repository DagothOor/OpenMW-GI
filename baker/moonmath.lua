-- InteriorGI: the two moons as light sources at night.
--
-- The engine lights the night with the "sun" light running back along the
-- sun's own arc (weather.cpp: sunDir = (-400 orbit, 75, -100)), wherever the
-- moons really are and even when no moon is in the sky.  This module computes
-- where Masser and Secunda actually are (a port of MWWorld::MoonModel and of
-- MWRender::Moon::setState, checked against the engine's unit tests), how
-- much light each of them gives, and how to read the baked horizon maps for
-- them: those maps only hold the sun's arc, so each moon is projected onto the
-- closest point of that arc; the further it is off the arc, the softer the
-- shadow and the more the full sky dome occlusion replaces it.

local M = {}

-- Morrowind.ini [Moons] / [Weather] defaults.  Lua cannot read the fallback
-- values: if a mod changes them, change them here too.
M.SUNRISE = 6.0    -- Weather_Sunrise_Time
M.SUNSET = 18.0    -- Weather_Sunset_Time
M.MOONS = {
    Masser = { size = 55, axis = 35, speed = 0.5, inc = 1.0, fadeIn0 = 14, fadeIn1 = 15, fadeOut0 = 7, fadeOut1 = 10,
               fadeStart = 50, fadeEnd = 40, earlyFade = 0.5 },
    Secunda = { size = 20, axis = 50, speed = 0.6, inc = 1.2, fadeIn0 = 14, fadeIn1 = 15, fadeOut0 = 7, fadeOut1 = 10,
                fadeStart = 50, fadeEnd = 30, earlyFade = 0.5 },
}

local DAYS_PER_PHASE, PHASES = 3, 8
local DAYS_PER_CYCLE = DAYS_PER_PHASE * PHASES
local START_INCREMENTS, EPS, ONE_MINUTE = 17, 1e-4, 0.0167

local function hourOfDay(h)
    h = math.fmod(h, 24.0)
    if h < 0 then h = h + 24.0 end
    return h
end

local function cmod(a, b)   -- C++ integer remainder (truncates towards zero)
    local r = math.fmod(a, b)
    return r
end

local function dayOfCycle(d)
    local r = cmod(d - 1, DAYS_PER_CYCLE)
    if r < 0 then r = r + DAYS_PER_CYCLE end
    return r
end

local Moon = {}
Moon.__index = Moon

function M.newMoon(p, sunrise, sunset)
    local m = setmetatable({ p = p, sunrise = sunrise or M.SUNRISE, sunset = sunset or M.SUNSET }, Moon)
    local dayLength = m.sunset - m.sunrise
    m.dph = dayLength ~= 0 and p.speed * 180.0 / dayLength or 0.0
    if m.dph >= 0 then m.dph = math.max(m.dph, 180.0 / 23.0) end
    m.inc = math.fmod(p.inc, 24.0)
    m.cycle = {}
    local first = 1 - DAYS_PER_CYCLE
    local cur = m:riseHour(first)
    for d = first + 1, DAYS_PER_CYCLE do
        local nxt = m:riseHour(d)
        local h = m:handoverHour(cur, nxt)
        if d >= 1 then m.cycle[dayOfCycle(d)] = { cur, h } end
        if h < 24.0 then cur = nxt end
    end
    return m
end

function Moon:rotation(h) return self.dph * h end
function Moon:untilVisible() local r = self:rotation(1) return r ~= 0 and (self.p.fadeEnd - self.p.earlyFade) / r or 0 end
function Moon:untilInvisible() local r = self:rotation(1) return r ~= 0 and (180 - self.p.fadeEnd + self.p.earlyFade) / r or 0 end

function Moon:riseHour(day)
    if self.inc == 0 then return 0.0 end
    local skipped = (DAYS_PER_CYCLE - math.abs(DAYS_PER_CYCLE / self.inc))
        * math.floor((day + START_INCREMENTS - 1) / DAYS_PER_CYCLE)
    local r = math.fmod(self.inc * (day + START_INCREMENTS - 1 - skipped), 24.0)
    if self.inc < 0 and r > EPS then r = r - 24.0 end
    if self.inc >= 0 and r <= EPS then r = r + 24.0 end
    return r
end

function Moon:hourlyAlpha(g)
    local p = self.p
    local fof = p.fadeIn0 > p.fadeOut1 and p.fadeOut1 - ONE_MINUTE or p.fadeOut1
    if g >= p.fadeOut0 and g < fof then return (fof - g) / (fof - p.fadeOut0) end
    if g >= fof and g < p.fadeIn0 then return 0.0 end
    if g >= p.fadeIn0 and g < p.fadeIn1 then return (g - p.fadeIn0) / (p.fadeIn1 - p.fadeIn0) end
    return 1.0
end

function Moon:handoverHour(prev, nxt)
    local function invisibleHour(g, r)
        local t = hourOfDay(g - r)
        return t < self:untilVisible() or t >= self:untilInvisible() - EPS
    end
    local function invisible(g)
        local tr = self:hourlyAlpha(g) <= 0.0
        return (tr or invisibleHour(g, prev)) and (invisibleHour(g, nxt) or (tr and g < self.sunrise))
    end
    if invisible(0.0) then return 0.0 end
    local fade = self.p.fadeOut1 - ONE_MINUTE
    local pi = hourOfDay(prev + self:untilInvisible())
    local ni = hourOfDay(nxt + self:untilInvisible())
    local h = 999.0
    if fade >= 0 and invisible(fade) then h = fade end
    if invisible(pi) then h = math.min(h, pi) end
    if invisible(ni) then h = math.min(h, ni) end
    return h
end

function Moon:angle(g, rise)
    local t = g - rise
    if t < 0 then t = t + 24.0 end
    local a = self:rotation(t)
    return math.abs(a) < 180.0 and a or 0.0
end

function Moon:earlyAlpha(a)
    local p = self.p
    if a <= 0 and p.fadeEnd >= p.earlyFade then return 0.0 end
    local a1, e2 = p.fadeEnd - p.earlyFade, 180.0 - p.fadeEnd
    local a2 = e2 + p.earlyFade
    if a >= a1 and a < p.fadeEnd then return (a - a1) / p.earlyFade end
    if a >= p.fadeEnd and a < e2 then return 1.0 end
    if a >= e2 and a < a2 then return (a2 - a) / p.earlyFade end
    return 0.0
end

-- totalHours = days passed * 24 + game hour (core.getGameTime() / 3600)
function Moon:state(totalHours)
    local day = math.floor(totalHours / 24)
    local g = totalHours - 24 * day
    local today = self.cycle[dayOfCycle(day)]
    local post = g >= today[2]
    local rise = post and self.cycle[dayOfCycle(day + 1)][1] or today[1]
    local a = self:angle(g, rise)
    local phase = math.floor((post and day + 1 or day) / DAYS_PER_PHASE) % PHASES
    return { angle = a, phase = phase, alpha = self:earlyAlpha(a) * self:hourlyAlpha(g) }
end

-- osg::Quat, as MWRender::Moon::setState uses it: rotX * rotZ * (0, 1, 0)
local function quat(angle, x, y, z)
    local s = math.sin(0.5 * angle)
    return { x * s, y * s, z * s, math.cos(0.5 * angle) }
end
local function qmul(q, r)
    return { r[4] * q[1] + r[1] * q[4] + r[2] * q[3] - r[3] * q[2],
             r[4] * q[2] - r[1] * q[3] + r[2] * q[4] + r[3] * q[1],
             r[4] * q[3] + r[1] * q[2] - r[2] * q[1] + r[3] * q[4],
             r[4] * q[4] - r[1] * q[1] - r[2] * q[2] - r[3] * q[3] }
end
local function cross(a, b)
    return { a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1] }
end
local function qrot(q, v)
    local qv = { q[1], q[2], q[3] }
    local uv = cross(qv, v)
    local uuv = cross(qv, uv)
    return { v[1] + uv[1] * 2 * q[4] + uuv[1] * 2, v[2] + uv[2] * 2 * q[4] + uuv[2] * 2,
             v[3] + uv[3] * 2 * q[4] + uuv[3] * 2 }
end

-- world direction towards the moon (x east, y north, z up)
function M.moonDir(angleDeg, axisDeg)
    local rx = quat(math.rad(angleDeg), 1, 0, 0)
    local rz = quat(math.rad(axisDeg), 0, 0, 1)
    return qrot(qmul(rx, rz), { 0, 1, 0 })
end

-- the direction the horizon maps were baked for (horizon.py sun_dir)
local function arcDir(o, matchSun)
    local x, y, z = 400.0 * o, -75.0, matchSun and (400.0 - math.abs(400.0 * o)) or 100.0
    local n = math.sqrt(x * x + y * y + z * z)
    return { x / n, y / n, z / n }
end
local function dot(a, b) return a[1] * b[1] + a[2] * b[2] + a[3] * b[3] end

-- closest point of the baked arc to direction d: orbit, angle off the arc (rad),
-- angle between two of the NSTEP baked sun positions there (rad)
function M.closestArc(d, matchSun, nstep)
    nstep = nstep or 31
    local best, bo = -2, 0
    for i = 0, 200 do
        local o = -1 + 2 * i / 200
        local c = dot(arcDir(o, matchSun), d)
        if c > best then best, bo = c, o end
    end
    local lo, hi = math.max(-1, bo - 0.01), math.min(1, bo + 0.01)
    for _ = 1, 40 do
        local m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if dot(arcDir(m1, matchSun), d) < dot(arcDir(m2, matchSun), d) then lo = m1 else hi = m2 end
    end
    bo = 0.5 * (lo + hi)
    local c = math.max(-1, math.min(1, dot(arcDir(bo, matchSun), d)))
    local h = 1.0 / (nstep - 1)   -- half a step either side = one step of orbit
    local o1, o2 = math.max(-1, bo - h), math.min(1, bo + h)
    local stepAng = math.acos(math.max(-1, math.min(1, dot(arcDir(o1, matchSun), arcDir(o2, matchSun)))))
    stepAng = stepAng * (2 * h) / math.max(o2 - o1, 1e-6)
    return bo, math.acos(c), math.max(stepAng, 1e-4)
end

local function smoothstep(a, b, x)
    local t = math.max(0, math.min(1, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)
end

-- How to read the horizon map for a moon at direction d:
--   orbit  : position on the baked arc closest to the moon
--   spread : penumbra in baked steps (moon disc + the uncertainty of being off the arc)
--   dome   : 0 = the arc point stands for the moon, 1 = only the sky dome occlusion is known
M.ARC_TRUST = math.rad(8)    -- closer to the arc than this: its shadow is the moon's
M.ARC_LOST = math.rad(35)    -- further away: the arc says nothing about this direction
function M.arcParams(d, sizeDeg, matchSun, nstep)
    local o, dev, step = M.closestArc(d, matchSun, nstep)
    local halfDisc = math.rad(0.25 * sizeDeg / 55)   -- Masser (55) ~ 0.5 degrees across... scaled by size
    local spreadAng = halfDisc + 0.5 * math.min(dev, M.ARC_LOST)
    return o, math.min(spreadAng / step, 4.0), smoothstep(M.ARC_TRUST, M.ARC_LOST, dev), dev
end

-- Light of a moon relative to a full Masser: its alpha in the sky (rise / set,
-- daytime fade), the lit part of its disc, its disc area.  Clouds are applied
-- in the shader (omw.sunVis, the same factor the engine fades the moons with).
function M.weight(alpha, phaseValue, size)
    local lit = (phaseValue or 4) / 4.0
    local area = (size / M.MOONS.Masser.size) ^ 2
    return math.max(0, alpha) * lit * area
end

-- phase index (0 Full .. 7 WaxingGibbous, MoonState::Phase) -> MWScript value
local PHASE_VALUE = { [0] = 4, 3, 2, 1, 0, 1, 2, 3 }
function M.phaseValue(phase) return PHASE_VALUE[phase] or 0 end

return M
