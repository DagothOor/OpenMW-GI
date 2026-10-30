-- InteriorGI: night light from the real moons (Masser and Secunda).
--
-- The engine lights the night with its "sun" running back along the sun's
-- arc, wherever the moons really are and even when no moon is in the sky.
-- Every frame this script tells the exterior lighting shaders (igi_ext_*)
-- where each moon is and how much light it gives; the shaders then take the
-- night's direct light and shadows from the moons instead (uMoonMode = 1).
-- Without this script the shaders keep the engine's night light.

local core = require('openmw.core')
local util = require('openmw.util')
local postprocessing = require('openmw.postprocessing')
local moon = require('scripts.interiorgi.moonmath')

local models = {
    Masser = moon.newMoon(moon.MOONS.Masser),
    Secunda = moon.newMoon(moon.MOONS.Secunda),
}

local last = nil      -- game hours of the last update
local cached = nil    -- uniforms of the last update

-- the engine's own alpha and phase of the moons (same model; nil in interiors)
local function engineMoons()
    if not (core.weather and core.weather.getCurrentMoons) then return nil end
    local ok, list = pcall(core.weather.getCurrentMoons)
    if not ok or not list then return nil end
    local byName = {}
    for _, m in ipairs(list) do byName[m.name] = m end
    return byName
end

local function compute(hours)
    local eng = engineMoons()
    local out = {}
    for name, model in pairs(models) do
        local p = moon.MOONS[name]
        local st = model:state(hours)
        local d = moon.moonDir(st.angle, p.axis)
        local alpha, phaseValue = st.alpha, moon.phaseValue(st.phase)
        local e = eng and eng[name]
        if e then alpha, phaseValue = e.alpha, e.phaseValue end
        local w = alpha > 0 and moon.weight(alpha, phaseValue, p.size) or 0
        local o0, s0, d0, dev0 = moon.arcParams(d, p.size, false)
        local o1, s1, d1, dev1 = moon.arcParams(d, p.size, true)
        out[name] = {
            dir = util.vector4(d[1], d[2], d[3], w),
            arc = util.vector4(o0, s0, d0, dev0),
            arcM = util.vector4(o1, s1, d1, dev1),
        }
    end
    return out
end

local function push(shader, u)
    shader:setFloat('uMoonMode', 1.0)
    shader:setVector4('uMasser', u.Masser.dir)
    shader:setVector4('uSecunda', u.Secunda.dir)
    shader:setVector4('uMasserArc', u.Masser.arc)
    shader:setVector4('uMasserArcM', u.Masser.arcM)
    shader:setVector4('uSecundaArc', u.Secunda.arc)
    shader:setVector4('uSecundaArcM', u.Secunda.arcM)
end

local function onFrame()
    local hours = core.getGameTime() / 3600.0
    -- the moons move slowly: about every 6 game seconds is enough
    if not cached or not last or math.abs(hours - last) > 0.0017 then
        cached = compute(hours)
        last = hours
    end
    for _, shader in ipairs(postprocessing.getChain()) do
        local name = shader.name or ''
        if name:sub(1, 7):lower() == 'igi_ext' then
            pcall(push, shader, cached)
        end
    end
end

return {
    engineHandlers = {
        onFrame = onFrame,
        onLoad = function() last, cached = nil, nil end,
    },
}
