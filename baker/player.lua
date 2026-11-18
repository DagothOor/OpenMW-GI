-- InteriorGI: switch the baked lighting shader when the player changes cell,
-- and tell the shader where the flickering lights are.
local self = require('openmw.self')
local nearby = require('openmw.nearby')
local types = require('openmw.types')
local util = require('openmw.util')
local postprocessing = require('openmw.postprocessing')
local storage = require('openmw.storage')
local async = require('openmw.async')
local I = require('openmw.interfaces')
local ui = require('openmw.ui')
local core = require('openmw.core')
local cells = require('scripts.interiorgi.cells')
local flickerTypes = require('scripts.interiorgi.flicker')
-- designer's ambient colour per baked cell (InteriorGI.esp sets a grey carrier)
local okAmb, cellAmbient = pcall(require, 'scripts.interiorgi.ambient')
if not okAmb or type(cellAmbient) ~= 'table' then
    cellAmbient = {}
end
-- baked exterior regions: { shader, x0, y0, x1, y1 } (may be missing)
local okCells, extcells = pcall(require, 'scripts.interiorgi.extcells')
if not okCells or type(extcells) ~= 'table' then
    extcells = {}
end
local okExt, exteriors = pcall(require, 'scripts.interiorgi.exteriors')
if not okExt then
    exteriors = {}
end

-- user settings
local EXPOSURE_EV = 0.0      -- fixed exposure of the baked lighting in EV (linear light)
local EYE_ADAPTATION = true  -- exposure follows the brightness of the view (igi_exposure)
local FLICKER = 1.0          -- flame flicker amplitude (0 = steady, 2 = twice as strong)

local FLICKER_SHADER = nil  -- 'igi_flicker': flame flicker where nothing is baked (not finished)
local MAX_LIGHTS = 64                  -- size of uFlick in the shaders
local RESCAN = 1.0                     -- seconds between scans of lamps in the scene
local HAND_HEIGHT = 100                -- carried torch: game units above the feet

local EXPOSURE_SHADER = 'igi_exposure'
local EXT_DEFAULT = 'igi_ext_sky'

-- in-game settings (Options, Scripts, InteriorGI)
I.Settings.registerPage {
    key = 'InteriorGI',
    l10n = 'InteriorGI',
    name = 'pageName',
    description = 'pageDescription',
}
I.Settings.registerGroup {
    key = 'SettingsInteriorGI',
    page = 'InteriorGI',
    l10n = 'InteriorGI',
    name = 'groupName',
    permanentStorage = true,
    settings = {
        { key = 'contactLamps', renderer = 'number', default = 256, name = 'contactLampsName',
          description = 'contactLampsDescription', argument = { min = 0, max = 512, integer = true } },
        { key = 'contactSun', renderer = 'number', default = 64, name = 'contactSunName',
          description = 'contactSunDescription', argument = { min = 0, max = 512, integer = true } },
        { key = 'shadowDistance', renderer = 'number', default = 2048, name = 'shadowDistanceName',
          description = 'shadowDistanceDescription', argument = { min = 512, max = 32768, integer = true } },
        { key = 'horizon', renderer = 'number', default = 1, name = 'horizonName',
          description = 'horizonDescription', argument = { min = 0, max = 3, integer = true } },
        { key = 'ssao', renderer = 'checkbox', default = true, name = 'ssaoName',
          description = 'ssaoDescription' },
        { key = 'ssgi', renderer = 'checkbox', default = true, name = 'ssgiName',
          description = 'ssgiDescription' },
        { key = 'aoQuality', renderer = 'select', default = 'aoHigh', name = 'aoQualityName',
          description = 'aoQualityDescription',
          argument = { l10n = 'InteriorGI', items = { 'aoLow', 'aoMedium', 'aoHigh', 'aoUltra' } } },
        { key = 'smaa', renderer = 'checkbox', default = false, name = 'smaaName',
          description = 'smaaDescription' },
        { key = 'exposureLock', renderer = 'checkbox', default = false, name = 'exposureLockName',
          description = 'exposureLockDescription' },
        { key = 'readout', renderer = 'checkbox', default = false, name = 'readoutName',
          description = 'readoutDescription' },
        { key = 'showMode', renderer = 'checkbox', default = false, name = 'showModeName',
          description = 'showModeDescription' },
        { key = 'split', renderer = 'igiList', default = 'splitOff', name = 'splitName',
          description = 'splitDescription',
          argument = { l10n = 'InteriorGI', items = {
              'splitOff', 'splitNear', 'splitGI', 'splitAO', 'splitBake', 'splitDirect', 'splitEngine', 'splitLut' } } },
        { key = 'profile', renderer = 'igiList', default = 'profOff', name = 'profileName',
          description = 'profileDescription',
          argument = { l10n = 'InteriorGI', items = {
              'profOff', 'profLamps', 'profProbes', 'profMask', 'profSsgi', 'profEngine', 'profPass', 'profOldShadows' } } },
        { key = 'debugMode', renderer = 'igiList', default = 'dbgOff', name = 'debugViewName',
          description = 'debugViewDescription',
          argument = { l10n = 'InteriorGI', items = {
              'dbgOff', 'dbgShares', 'dbgEngine', 'dbgFactor', 'dbgIndirect', 'dbgBounce', 'dbgAO', 'dbgNear',
              'dbgExtSun', 'dbgExtShadowMap', 'dbgExtScreen', 'dbgExtSky', 'dbgExtProbes', 'dbgExtLamps',
              'dbgIntLamps', 'dbgIntLamp0', 'dbgIntLamp0Bright', 'dbgIntLamp0Depth', 'dbgIntDirect', 'dbgIntUnbaked', 'dbgContact', 'dbgClay' } } },
    },
}
local settings = storage.playerSection('SettingsInteriorGI')

-- debug view: list item -> uDebug in exteriors, in interiors (0 = normal
-- picture where the view does not exist)
local DEBUG = {
    dbgOff = { 0, 0 }, dbgShares = { 13, 13 }, dbgEngine = { 9, 9 }, dbgFactor = { 4, 4 }, dbgIndirect = { 10, 10 },
    dbgBounce = { 5, 5 }, dbgAO = { 11, 11 }, dbgNear = { 12, 12 },
    dbgExtSun = { 1, 0 }, dbgExtShadowMap = { 2, 0 }, dbgExtScreen = { 3, 0 }, dbgExtSky = { 6, 0 },
    dbgExtProbes = { 7, 0 }, dbgExtLamps = { 8, 0 },
    dbgIntLamps = { 0, 1 }, dbgIntLamp0 = { 0, 2 }, dbgIntLamp0Bright = { 0, 3 }, dbgIntLamp0Depth = { 0, 6 },
    dbgIntDirect = { 0, 7 }, dbgIntUnbaked = { 0, 8 }, dbgContact = { 14, 14 }, dbgClay = { 0, 15 },
}
-- screen AO/GI quality: list item -> slices (pairs of directions), steps per direction
local AO_QUALITY = { aoLow = { 1, 4 }, aoMedium = { 2, 4 }, aoHigh = { 2, 8 }, aoUltra = { 4, 8 } }
local function aoQuality()
    return AO_QUALITY[settings:get('aoQuality') or 'aoHigh'] or AO_QUALITY.aoHigh
end

-- split screen: list item -> uSplit of the cell shaders (7 = colour grade, igi_exposure)
local SPLIT = { splitOff = 0, splitNear = 1, splitGI = 2, splitAO = 3, splitBake = 4, splitDirect = 5,
    splitEngine = 6, splitLut = 7 }
-- measurement: list item -> uProfile (a part of the shader switched off)
local PROFILE = { profOff = 0, profLamps = 1, profProbes = 2, profMask = 3, profSsgi = 4, profEngine = 5, profPass = 6, profOldShadows = 7 }
local function profileValue()
    return PROFILE[settings:get('profile') or 'profOff'] or 0
end

local function splitValue()
    return SPLIT[settings:get('split') or 'splitOff'] or 0
end
local function debugValue(isExt)
    local d = DEBUG[settings:get('debugMode') or 'dbgOff'] or DEBUG.dbgOff
    return isExt and d[1] or d[2]
end
local function onOff(key)
    local v = settings:get(key)
    if v == nil then
        v = true
    end
    return v and 1 or 0
end

local current = nil
local exposure = nil
local currentKey = false
local staticLights = {}  -- { pos, code } of flickering lamps in the scene
local rescanTimer = 0

local function cellKey(cell)
    if cell == nil then
        return nil
    end
    if cell.isExterior then
        local p = self.position
        -- the cell's variant with the far baked shadows of its 3x3 cells (far.py)
        local ck = string.format('%d,%d', math.floor(p.x / 8192), math.floor(p.y / 8192))
        if extcells[ck] then
            return 'ext:' .. extcells[ck]
        end
        for _, r in ipairs(exteriors) do
            if p.x >= r[2] and p.y >= r[3] and p.x <= r[4] and p.y <= r[5] then
                return 'ext:' .. r[1]
            end
        end
        return 'ext:' .. EXT_DEFAULT  -- no probes here: open sky model
    end
    return string.lower(cell.name or cell.id or '')
end

-- stable per-object number 0..996, so every lamp flickers its own way
local function seedOf(obj)
    local s = 0
    local id = tostring(obj.id)
    for i = 1, #id do
        s = (s * 31 + string.byte(id, i)) % 997
    end
    return s
end

local function typeOfLight(obj)
    local rec = types.Light.record(obj)
    if rec == nil then
        return nil
    end
    return flickerTypes[string.lower(tostring(rec.id))]
end

local MAX_HERE = 128                   -- size of uHere in the shaders
local hereList = nil                   -- positions of the light objects in the scene, nil = too many
local scansHere = 0                    -- scans since the last cell change

-- false only for an object switched off by a script (obj.enabled may be
-- missing in older builds: then every object counts as enabled)
local function isEnabled(obj)
    local ok, e = pcall(function() return obj.enabled end)
    return not ok or e ~= false
end

-- light objects gone since the last scan: their light dies away over
-- FADE_GONE seconds instead of switching off (the scan comes up to RESCAN
-- late anyway)
local FADE_GONE = 1.5
local fading = {}                      -- { pos = vector3, w = 1..0 }
local prevHere = nil

local function near(a, b)
    return (a - b):length() < 1.0
end

local function updateFading(here)
    if prevHere and here then
        for _, p in ipairs(prevHere) do
            local still = false
            for _, q in ipairs(here) do
                if near(p, q) then still = true break end
            end
            if not still then
                table.insert(fading, { pos = p, w = 1.0 })
            end
        end
        -- put back: no longer fading
        for i = #fading, 1, -1 do
            for _, q in ipairs(here) do
                if near(fading[i].pos, q) then table.remove(fading, i) break end
            end
        end
    end
    prevHere = here
end

local function scanStatic()
    staticLights = {}
    local here = {}
    for _, obj in ipairs(nearby.items) do
        if types.Light.objectIsInstance(obj) and obj.count > 0 and isEnabled(obj) then
            table.insert(here, obj.position)
            local t = typeOfLight(obj)
            if t then
                table.insert(staticLights, { pos = obj.position, code = t * 1000 + seedOf(obj) })
            end
        end
    end
    if #here > MAX_HERE then
        hereList = nil
        prevHere = nil
        fading = {}
    else
        hereList = here
        updateFading(here)
    end
end

-- the light objects present now, for the baked lamps (flicker pass):
-- a lamp taken or disabled gives no light
local function sendHere(shader)
    if hereList == nil then
        pcall(shader.setFloat, shader, 'uHereN', -1.0)
        return
    end
    local arr = {}
    local n = 0
    for _, p in ipairs(hereList) do
        n = n + 1
        arr[n] = util.vector4(p.x, p.y, p.z, 1)
    end
    for _, f in ipairs(fading) do
        if n >= MAX_HERE then break end
        n = n + 1
        arr[n] = util.vector4(f.pos.x, f.pos.y, f.pos.z, f.w)
    end
    for i = n + 1, MAX_HERE do
        arr[i] = util.vector4(0, 0, 0, 0)
    end
    pcall(shader.setVector4Array, shader, 'uHere', arr)
    pcall(shader.setFloat, shader, 'uHereN', n)
end

local function collect()
    local list = {}
    for _, l in ipairs(staticLights) do
        table.insert(list, l)
    end
    local slot = types.Actor.EQUIPMENT_SLOT.CarriedLeft
    for _, actor in ipairs(nearby.actors) do
        local ok, item = pcall(types.Actor.getEquipment, actor, slot)
        if ok and item and types.Light.objectIsInstance(item) then
            local t = typeOfLight(item)
            if t then
                table.insert(list, {
                    pos = actor.position + util.vector3(0, 0, HAND_HEIGHT),
                    code = t * 1000 + seedOf(actor),
                })
            end
        end
    end
    -- nearest first, the shader takes at most MAX_LIGHTS
    local p = self.position
    table.sort(list, function(a, b) return (a.pos - p):length2() < (b.pos - p):length2() end)
    local arr = {}
    for i = 1, MAX_LIGHTS do
        local l = list[i]
        if l then
            arr[i] = util.vector4(l.pos.x, l.pos.y, l.pos.z, l.code)
        else
            arr[i] = util.vector4(0, 0, 0, 0)
        end
    end
    return arr
end

-- SMAA antialiasing: last in the chain, on the finished frame
local smaa = nil
local function applySmaa()
    local want = settings:get('smaa') and true or false
    if smaa == nil then
        if not want then
            return
        end
        local ok, shader = pcall(postprocessing.load, 'igi_smaa')
        if not ok or shader == nil then
            return
        end
        smaa = shader
    end
    if want and not smaa:isEnabled() then
        smaa:enable()
    elseif not want and smaa:isEnabled() then
        smaa:disable()
    end
end

-- debug settings of igi_exposure
local function applyExposure()
    if not exposure then
        return
    end
    pcall(exposure.setFloat, exposure, 'uLock', settings:get('exposureLock') and 1 or 0)
    pcall(exposure.setFloat, exposure, 'uReadout', settings:get('readout') and 1 or 0)
    pcall(exposure.setFloat, exposure, 'uLutDebug', splitValue() == 7 and 1 or 0)
    applySmaa()
end

-- eye adaptation stays on everywhere, after the baked lighting
local function ensureExposure()
    if not EYE_ADAPTATION or exposure ~= nil then
        return
    end
    local ok, shader = pcall(postprocessing.load, EXPOSURE_SHADER)
    if not ok or shader == nil then
        exposure = false
        print('InteriorGI: cannot load ' .. EXPOSURE_SHADER .. ': ' .. tostring(shader))
        return
    end
    if not shader:isEnabled() then
        shader:enable(0)
    end
    exposure = shader
    applyExposure()
end

-- the settings into the active shader
local function applySettings()
    applyExposure()
    if current == nil then
        return
    end
    if string.sub(currentKey or '', 1, 4) == 'ext:' then
        pcall(current.setFloat, current, 'uContactLength', settings:get('contactSun') or 64)
        pcall(current.setFloat, current, 'uContactThickness', 12)
        pcall(current.setFloat, current, 'uHorizonShadows', settings:get('horizon') or 1)
        pcall(current.setFloat, current, 'uShadowDistance', settings:get('shadowDistance') or 2048)
        pcall(current.setFloat, current, 'uContactLamps', settings:get('contactLamps') or 256)
        pcall(current.setFloat, current, 'uDebug', debugValue(true))
        pcall(current.setFloat, current, 'uSSAO', onOff('ssao'))
        pcall(current.setFloat, current, 'uSSGI', onOff('ssgi'))
        pcall(current.setFloat, current, 'uAoSlices', aoQuality()[1])
        pcall(current.setFloat, current, 'uAoSteps', aoQuality()[2])
        pcall(current.setFloat, current, 'uReadout', settings:get('readout') and 1 or 0)
        pcall(current.setFloat, current, 'uSplit', splitValue())
        pcall(current.setFloat, current, 'uProfile', profileValue())
    else
        pcall(current.setFloat, current, 'uContactLength', settings:get('contactLamps') or 256)
        pcall(current.setFloat, current, 'uContactThickness', 12)
        pcall(current.setFloat, current, 'uDebug', debugValue(false))
        pcall(current.setFloat, current, 'uSSAO', onOff('ssao'))
        pcall(current.setFloat, current, 'uSSGI', onOff('ssgi'))
        pcall(current.setFloat, current, 'uAoSlices', aoQuality()[1])
        pcall(current.setFloat, current, 'uAoSteps', aoQuality()[2])
        pcall(current.setFloat, current, 'uReadout', settings:get('readout') and 1 or 0)
        pcall(current.setFloat, current, 'uSplit', splitValue())
        pcall(current.setFloat, current, 'uProfile', profileValue())
    end
end
-- name of the active debug view / split / measurement at the top of the
-- screen (setting 'showMode'), so it is seen on screenshots
local modeLabel = nil
local function updateModeLabel()
    local parts = {}
    if settings:get('showMode') then
        local l10n = core.l10n('InteriorGI')
        local d = settings:get('debugMode') or 'dbgOff'
        local sp = settings:get('split') or 'splitOff'
        local pr = settings:get('profile') or 'profOff'
        if d ~= 'dbgOff' then table.insert(parts, l10n('debugViewName') .. ': ' .. l10n(d)) end
        if sp ~= 'splitOff' then table.insert(parts, l10n('splitName') .. ': ' .. l10n(sp)) end
        if pr ~= 'profOff' then table.insert(parts, l10n('profileName') .. ': ' .. l10n(pr)) end
    end
    local text = table.concat(parts, '   |   ')
    if text == '' then
        if modeLabel then modeLabel:destroy(); modeLabel = nil end
        return
    end
    local layout = {
        layer = 'HUD',
        type = ui.TYPE.Text,
        props = {
            text = text,
            textSize = 18,
            textColor = util.color.rgb(1, 1, 1),
            textShadow = true,
            textShadowColor = util.color.rgb(0, 0, 0),
            relativePosition = util.vector2(0.5, 0.0),
            anchor = util.vector2(0.5, 0.0),
            position = util.vector2(0, 4),
        },
    }
    if modeLabel then
        modeLabel.layout = layout
        modeLabel:update()
    else
        modeLabel = ui.create(layout)
    end
end

-- Window light (interiors baked with window glass, igiWin): the sky outside
-- the windows.  core.weather answers only in an active exterior cell, so the
-- weather is noted while outside (and saved with the game); inside, the sky
-- colour is that weather's colour at the current hour.
local lastWeather = nil   -- { cur = record id, nxt = record id or nil, tr = 0..1 }
local function noteWeather()
    local cell = self.cell
    if cell == nil or not (cell.isExterior or cell.isQuasiExterior) then
        return
    end
    local ok, w = pcall(core.weather.getCurrent, cell)
    if not ok or w == nil then
        return
    end
    local okN, n = pcall(core.weather.getNext, cell)
    local okT, tr = pcall(core.weather.getTransition, cell)
    lastWeather = {
        cur = tostring(w.recordId),
        nxt = (okN and n ~= nil) and tostring(n.recordId) or nil,
        tr = (okT and type(tr) == 'number') and tr or 0,
    }
end

-- weather colours are given for sunrise, day, sunset and night; between
-- them linearly (OpenMW's default sunrise 6 h and sunset 18 h, 2 h each)
local TOD = { { 0, 'night' }, { 4.5, 'night' }, { 6, 'sunrise' }, { 8, 'day' }, { 17, 'day' },
              { 18.5, 'sunset' }, { 20.5, 'night' }, { 24, 'night' } }
local function linColor(c)
    return util.vector3(math.max(c.r, 0) ^ 2.2, math.max(c.g, 0) ^ 2.2, math.max(c.b, 0) ^ 2.2)
end
local function todColor(interp, h)
    for i = 1, #TOD - 1 do
        local a, b = TOD[i], TOD[i + 1]
        if h <= b[1] then
            local f = (h - a[1]) / math.max(b[1] - a[1], 1e-6)
            return linColor(interp[a[2]]) * (1 - f) + linColor(interp[b[2]]) * f
        end
    end
    return linColor(interp.night)
end
local function weatherSky(id, h)
    local ok, sky, amb = pcall(function()
        local rec = core.weather.records[id]
        return todColor(rec.skyColor, h), todColor(rec.ambientColor, h)
    end)
    if not ok then
        return nil
    end
    -- as the exterior shader's sky light: at night the sky colour is near
    -- black and the night's light is in the ambient, so the larger of the two
    local day = math.min(math.max((h - 5.5) / 1.5, 0), 1) * math.min(math.max((20 - h) / 1.5, 0), 1)
    local night = util.vector3(math.max(sky.x, amb.x), math.max(sky.y, amb.y), math.max(sky.z, amb.z))
    return night * (1 - day) + sky * day
end
local function windowSky()
    local h = (core.getGameTime() / 3600) % 24
    local w = lastWeather or { cur = 'clear', tr = 0 }
    local sky = weatherSky(w.cur, h) or weatherSky('clear', h) or util.vector3(0, 0, 0)
    if w.nxt ~= nil and (w.tr or 0) > 0 then
        local s2 = weatherSky(w.nxt, h)
        if s2 ~= nil then
            sky = sky * (1 - w.tr) + s2 * w.tr
        end
    end
    return sky
end
local function sendWindowSky(shader)
    pcall(shader.setVector3, shader, 'uWinSky', windowSky())
end

settings:subscribe(async:callback(function() applySettings(); updateModeLabel() end))

local function switchTo(key)
    if current ~= nil then
        current:disable()
        current = nil
    end
    if key == nil then
        return
    end
    local shaderName = cells[key] or FLICKER_SHADER
    local isExt = string.sub(key, 1, 4) == 'ext:'
    if isExt then
        shaderName = string.sub(key, 5)
    end
    if shaderName == nil then
        return
    end
    local okLoad, shader = pcall(postprocessing.load, shaderName)
    if (not okLoad or shader == nil) and isExt and shaderName ~= EXT_DEFAULT then
        -- region listed but its shader is missing: the open sky model
        print('InteriorGI: cannot load ' .. tostring(shaderName) .. ', using ' .. EXT_DEFAULT)
        shaderName = EXT_DEFAULT
        okLoad, shader = pcall(postprocessing.load, shaderName)
    end
    if not okLoad or shader == nil then
        print('InteriorGI: cannot load ' .. tostring(shaderName) .. ': ' .. tostring(shader))
        return
    end
    shader:enable(0)   -- first in the chain, before eye adaptation, tone mapping or bloom
    if isExt then
        current = shader
        applySettings()
        return
    end
    if cells[key] then
        shader:setFloat('uExposure', EXPOSURE_EV)
        local a = cellAmbient[key]
        if a then
            pcall(shader.setVector3, shader, 'uCellAmbient', util.vector3(a[1], a[2], a[3]))
        end
    end
    shader:setFloat('uFlicker', FLICKER)
    sendWindowSky(shader)
    current = shader
    applySettings()
end

return {
    engineHandlers = {
        onUpdate = function(dt)
            ensureExposure()
            noteWeather()
            local key = cellKey(self.cell)
            if key ~= currentKey then
                currentKey = key
                switchTo(key)
                rescanTimer = 0
                scansHere = 0
                prevHere = nil
                fading = {}
                if current then
                    pcall(current.setFloat, current, 'uHereN', -1.0)
                end
            end
            if current == nil then
                return
            end
            rescanTimer = rescanTimer - dt
            if rescanTimer <= 0 then
                rescanTimer = RESCAN
                scanStatic()
                -- the first scan after entering may run before the cell's
                -- objects are listed: it would switch every lamp off
                scansHere = scansHere + 1
                if scansHere >= 2 and string.sub(currentKey or '', 1, 4) ~= 'ext:' then
                    sendHere(current)
                end
                if string.sub(currentKey or '', 1, 4) ~= 'ext:' then
                    sendWindowSky(current)
                end
            elseif #fading > 0 and scansHere >= 2 then
                for i = #fading, 1, -1 do
                    fading[i].w = fading[i].w - dt / FADE_GONE
                    if fading[i].w <= 0 then table.remove(fading, i) end
                end
                sendHere(current)
            end
            if string.sub(currentKey or '', 1, 4) ~= 'ext:' then
                pcall(current.setVector4Array, current, 'uFlick', collect())
            end
        end,
        onSave = function()
            return { weather = lastWeather }
        end,
        onLoad = function(data)
            currentKey = false
            if type(data) == 'table' and type(data.weather) == 'table' then
                lastWeather = data.weather
            end
            updateModeLabel()
        end,
        onInit = function()
            updateModeLabel()
        end,
    },
}
