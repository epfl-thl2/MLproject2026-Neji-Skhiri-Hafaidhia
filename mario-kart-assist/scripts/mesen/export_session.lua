-- Run this during a time trial replay or live race after the smoke test works.
-- Give every race a unique session ID. Reload the script for a new race.
local SESSION_ID = "yourname_mariocircuit1_001"
local FRAME_STRIDE = 6  -- About 10 samples per second for NTSC gameplay.

assert(SESSION_ID:match("^[%w_%-]+$"), "Session ID must contain only letters, digits, underscores or hyphens.")
assert(FRAME_STRIDE >= 1 and FRAME_STRIDE % 1 == 0, "FRAME_STRIDE must be a positive integer.")

local folder = emu.getScriptDataFolder()
assert(folder ~= "", "Enable 'Allow access to I/O and OS functions'.")
local manifestPath = folder .. "/" .. SESSION_ID .. "_manifest.csv"

local existing = io.open(manifestPath, "rb")
if existing then
    existing:close()
    error("A manifest already exists for this session. Choose a new session ID.")
end

local manifest = assert(io.open(manifestPath, "w"))
assert(manifest:write("session_id,frame_index,frame_path,steering,pressed_buttons\n"))
assert(manifest:flush())

local frameIndex = 0
local latestInput = nil
local exported = 0

local function onInput()
    latestInput = emu.getInput(0)
end

local function onFrame()
    frameIndex = frameIndex + 1
    local input = latestInput
    latestInput = nil
    if frameIndex % FRAME_STRIDE ~= 0 or input == nil then
        return
    end

    local pressed = {}
    local left, right = false, false
    for button, value in pairs(input) do
        if value == true or value == 1 then
            local name = tostring(button):lower()
            pressed[#pressed + 1] = name
            if name == "left" then left = true end
            if name == "right" then right = true end
        end
    end
    if left and right then return end
    table.sort(pressed)

    local steering = "straight"
    if left then steering = "left" end
    if right then steering = "right" end

    local filename = string.format("%s_frame_%08d.png", SESSION_ID, frameIndex)
    local png = emu.takeScreenshot()
    assert(type(png) == "string" and png:sub(1, 8) == "\137PNG\r\n\26\n", "No PNG screenshot returned.")
    local file = assert(io.open(folder .. "/" .. filename, "wb"))
    assert(file:write(png))
    assert(file:close())

    assert(manifest:write(string.format("%s,%d,%s,%s,%s\n", SESSION_ID, frameIndex,
        filename, steering, table.concat(pressed, "|"))))
    assert(manifest:flush())
    exported = exported + 1
end

local function onStop()
    manifest:close()
    emu.log(string.format("Exported %d screenshots to %s", exported, folder))
end

emu.addEventCallback(onInput, emu.eventType.inputPolled)
emu.addEventCallback(onFrame, emu.eventType.endFrame)
emu.addEventCallback(onStop, emu.eventType.scriptEnded)
emu.log("Export started: " .. manifestPath)
