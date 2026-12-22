-- Maps the review manuscript onto the paper layout. Prose and numbers stay in
-- paper/kulambo_whitepaper.md and paper/tables/; this file only places them.

local REPO = "https://github.com/miraflowwer/kulambo/blob/main/"
local CHAPTERS = {
  ["1"] = { "I", "Introduction" },
  ["3"] = { "II", "Data and Methods" },
  ["5"] = { "III", "Results" },
  ["6"] = { "IV", "Limitations, Conclusions, and Recommendations" },
}
local LANDSCAPE_COLUMNS = 8

local paper_dir, figure_dir

local function latex(blocks)
  return (pandoc.write(pandoc.Pandoc(blocks), "latex", { wrap_text = "none" }):gsub("%s+$", ""))
end

local function inlines_tex(inlines)
  return latex({ pandoc.Plain(inlines) })
end

local function raw(text)
  return pandoc.RawBlock("latex", text)
end

local ESCAPES = {
  ["\\"] = "\\textbackslash{}", ["{"] = "\\{", ["}"] = "\\}", ["$"] = "\\$", ["&"] = "\\&",
  ["#"] = "\\#", ["%"] = "\\%", ["_"] = "\\_", ["^"] = "\\^{}", ["~"] = "\\textasciitilde{}",
}

-- Identifiers and hashes get break points so they never run into the margin.
local function code_tex(text)
  local out, previous = {}, " "
  local is_hash = text:match("^%x+$") and #text >= 32
  for _, cp in utf8.codes(text) do
    local ch = utf8.char(cp)
    -- Boxing a leading hyphen keeps command flags such as "-q" on one line.
    local flag = ch == "-" and previous == " "
    out[#out + 1] = flag and "\\mbox{-}" or ESCAPES[ch] or ch
    if is_hash or (ch:match("[_/@%.=%-,:]") and previous:match("%w")) then
      out[#out + 1] = "\\allowbreak{}"
    end
    previous = ch
  end
  return "\\code{" .. table.concat(out) .. "}"
end

local function link_references(inlines)
  local out = pandoc.List()
  local i = 1
  while i <= #inlines do
    local a, b, c = inlines[i], inlines[i + 1], inlines[i + 2]
    local prefix, kind
    if a.t == "Str" then prefix, kind = a.text:match("^(%(?)(%a+)$") end
    local spaced = b and (b.t == "Space" or b.t == "SoftBreak") and c and c.t == "Str"
    local key, tail
    if spaced and (kind == "Table" or kind == "Figure") then
      key, tail = c.text:match("^(%d+)(%p*)$")
    elseif spaced and kind == "Appendix" then
      key, tail = c.text:match("^([AB])(%p*)$")
    end
    if key then
      out:insert(pandoc.RawInline("latex", string.format(
        "%s\\hyperref[%s:%s]{%s~%s}%s", prefix, kind:lower(), key, kind, key, tail)))
      i = i + 3
    else
      out:insert(a)
      i = i + 1
    end
  end
  return out
end

local body_filter = {
  { Code = function(el) return pandoc.RawInline("latex", code_tex(el.text)) end,
    Link = function(el)
      if not el.target:match("^%a+:") and not el.target:match("^#") then
        el.target = REPO .. "paper/" .. el.target
      end
      -- DOIs printed as text need break points as well.
      local text = pandoc.utils.stringify(el.content)
      if text:match("^doi:") then
        el.content = { pandoc.RawInline("latex", (text:gsub("_", "\\_"):gsub("[/.]", "%0\\allowbreak{}"))) }
      end
      return el
    end },
  { Inlines = link_references },
}

-- "**Figure 2.** Caption" or "**Table 1.** Caption [label](tables/file.md)"
local function caption_parts(block)
  if not block or block.t ~= "Para" or block.content[1].t ~= "Strong" then return nil end
  local kind, number = pandoc.utils.stringify(block.content[1]):match("^(%a+) (%d+)%.$")
  if kind ~= "Figure" and kind ~= "Table" then return nil end
  local text, source = pandoc.List(), nil
  for i = 2, #block.content do
    local el = block.content[i]
    if el.t == "Link" and el.target:match("^tables/.*%.md$") then
      source = el.target
    else
      text:insert(el)
    end
  end
  while text[1] and text[1].t == "Space" do text:remove(1) end
  while text[#text] and text[#text].t == "Space" do text:remove(#text) end
  return kind, tonumber(number), text, source
end

local function short_caption(text)
  local out = pandoc.List()
  for _, el in ipairs(text) do
    out:insert(el)
    if el.t == "Str" and el.text:match("[^%.]%.$") then break end
  end
  return inlines_tex(out):gsub("%.$", "")
end

local counters = { Figure = 0, Table = 0 }
local function check_number(kind, number)
  counters[kind] = counters[kind] + 1
  if counters[kind] ~= number then
    error(string.format("%s %d appears out of reading order (expected %d)", kind, number, counters[kind]))
  end
end

local function figure_tex(image, number, text)
  local file = image.src:match("([^/]+)%.svg$")
  local alt = pandoc.utils.stringify(image.caption):gsub("[{}\\%%#&_$]", "")
  return raw(table.concat({
    "\\begin{figure}[H]\\setstretch{1}\\centering",
    string.format("\\includegraphics[width=\\linewidth,alt={%s}]{%s/%s.pdf}", alt, figure_dir, file),
    string.format("\\caption[%s]{%s}\\label{figure:%d}", short_caption(text), inlines_tex(text), number),
    "\\end{figure}",
  }, "\n"))
end

local function cell_tex(cell)
  local blocks = pandoc.Blocks(cell.contents):walk(body_filter[1])
  return latex(blocks)
end

local function cell_text(cell)
  return pandoc.utils.stringify(pandoc.Blocks(cell.contents):walk({
    Code = function(el) return pandoc.Str(el.text) end }))
end

local function longest_word(text)
  local longest = 0
  for word in text:gmatch("[^%s_@/]+") do longest = math.max(longest, utf8.len(word) or #word) end
  return longest
end

local function table_tex(tbl, caption, number)
  local n = #tbl.colspecs
  local head = tbl.head.rows[1].cells
  local rows = tbl.bodies[1].body
  local weight, total = {}, 0
  for c = 1, n do
    local widest, word = 0, longest_word(cell_text(head[c]))
    for _, row in ipairs(rows) do
      local text = cell_text(row.cells[c])
      widest = math.max(widest, utf8.len(text) or #text)
      word = math.max(word, longest_word(text))
    end
    weight[c] = math.max(word + 1, math.min(widest, 24)) + 1
    total = total + weight[c]
  end
  local spec, headers = {}, {}
  for c = 1, n do
    local numeric = tostring(tbl.colspecs[c][1]) == "AlignRight"
    spec[c] = string.format(">{\\%s\\arraybackslash}p{\\dimexpr %.4f\\linewidth-2\\tabcolsep\\relax}",
      numeric and "raggedleft" or "raggedright", weight[c] / total)
    headers[c] = "\\bfseries " .. cell_tex(head[c])
  end
  local lines = { string.format("\\begin{longtable}{@{\\hspace{\\tabcolsep}}%s@{\\hspace{\\tabcolsep}}}", table.concat(spec)) }
  if caption then
    lines[#lines + 1] = string.format("\\caption[%s]{%s}\\label{table:%d}\\\\", short_caption(caption), inlines_tex(caption), number)
  end
  local header = "\\toprule\n" .. table.concat(headers, " & ") .. "\\\\\n\\midrule\n"
  lines[#lines + 1] = header .. "\\endfirsthead\n" .. header .. "\\endhead\n\\bottomrule\\endfoot"
  for _, row in ipairs(rows) do
    local cells = {}
    for c = 1, n do cells[c] = cell_tex(row.cells[c]) end
    lines[#lines + 1] = table.concat(cells, " & ") .. "\\\\[2pt]"
  end
  lines[#lines + 1] = "\\end{longtable}"
  return table.concat(lines, "\n")
end

local function included_table(source, number, caption)
  local handle = assert(io.open(paper_dir .. "/" .. source, "r"))
  local blocks = pandoc.read(handle:read("a"), "gfm+smart").blocks
  handle:close()
  local widest, panels = 0, 0
  for _, b in ipairs(blocks) do
    if b.t == "Table" then widest, panels = math.max(widest, #b.colspecs), panels + 1 end
  end
  local wide = widest > LANDSCAPE_COLUMNS
  local out = { wide and "\\begin{landscape}" or "\\par",
    "\\begingroup\\setstretch{1.05}\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{5pt}\\setlength{\\tabcolsep}{3pt}\\setlength{\\LTcapwidth}{\\linewidth}\\setlength{\\LTleft}{0pt}\\setlength{\\LTright}{0pt}"
      .. (wide and "\\fontsize{8.5}{10.5}\\selectfont" or "\\fontsize{9.5}{12}\\selectfont\\Needspace{12\\baselineskip}") }
  local notes = {}
  local first = true
  if panels > 1 then
    -- One caption covers every panel, so it stands above the first panel heading.
    out[#out + 1] = string.format("\\captionof{table}[%s]{%s}\\label{table:%d}\\vspace{6pt}",
      short_caption(caption), inlines_tex(caption), number)
    first = false
  end
  for _, b in ipairs(blocks) do
    if b.t == "Table" then
      out[#out + 1] = table_tex(b, first and caption or nil, number)
      for _, note in ipairs(notes) do out[#out + 1] = note end
      notes, first = {}, false
    elseif b.t == "Header" and b.level > 1 then
      out[#out + 1] = "\\Needspace{8\\baselineskip}{\\bfseries " .. inlines_tex(b.content) .. "\\par}"
    elseif b.t ~= "Header" then
      -- Notes that precede the first table move below it so the caption leads.
      local note = latex({ b:walk(body_filter[1]) }) .. "\\par"
      if first then notes[#notes + 1] = note else out[#out + 1] = note end
    end
  end
  out[#out + 1] = "\\endgroup" .. (wide and "\n\\end{landscape}" or "\\vspace{10pt}")
  return raw(table.concat(out, "\n"))
end

local function reference_list(list)
  local out = { "{\\setstretch{1.15}\\setlength{\\parskip}{9pt}\\raggedright" }
  for _, item in ipairs(list.content) do
    out[#out + 1] = "\\noindent\\hangindent=0.5in\\hangafter=1 " .. latex(pandoc.Blocks(item)) .. "\\par"
  end
  out[#out + 1] = "}"
  return raw(table.concat(out, "\n"))
end

local function manuscript_field(blocks, name)
  for _, b in ipairs(blocks) do
    if b.t == "Header" and b.level == 2 then break end
    if b.t == "Para" then
      local text = pandoc.write(pandoc.Pandoc({ b }), "plain", { wrap_text = "preserve" })
      local value = text:match(name .. ": ([^\n]+)")
      if value then return (value:gsub("%s+$", "")) end
    end
  end
  error("manuscript is missing the field " .. name)
end

function Pandoc(doc)
  paper_dir = pandoc.utils.stringify(doc.meta.paper_dir)
  figure_dir = pandoc.utils.stringify(doc.meta.figure_dir)
  local blocks = doc.blocks
  assert(blocks[1].t == "Header" and blocks[1].level == 1, "manuscript must open with its title")
  doc.meta.title = pandoc.MetaInlines(blocks[1].content)
  doc.meta.author = pandoc.MetaString(manuscript_field(blocks, "Author"))
  doc.meta.affiliation = pandoc.MetaString(manuscript_field(blocks, "Affiliation"))

  local front, body = pandoc.List(), pandoc.List()
  local target, zone = nil, "preamble"
  local i = 2
  while i <= #blocks do
    local b = blocks[i]
    if b.t == "Header" and b.level == 2 then
      local title = pandoc.utils.stringify(b.content)
      local number, name = title:match("^(%d+)%. (.+)$")
      local letter, appendix = title:match("^Appendix (%u)%. (.+)$")
      if title == "Abstract" then
        zone, target = "abstract", front
        front:insert(raw("\\matterhead{Abstract}{\\setstretch{1.35}"))
      elseif number then
        if zone == "abstract" then front:insert(raw("}")) end
        zone, target = "body", body
        local chapter = CHAPTERS[number]
        if chapter then body:insert(raw(string.format("\\chapteropen{%s}{%s}", chapter[1], chapter[2]))) end
        if not (chapter and chapter[2] == name) then
          body:insert(raw("\\sectionhead{" .. inlines_tex(b.content) .. "}"))
        end
      elseif letter then
        zone = "appendix"
        body:insert(raw(string.format("\\matterhead{Appendix %s. %s}\\label{appendix:%s}", letter, appendix, letter)))
      else
        zone = "references"
        body:insert(raw("\\matterhead{" .. title .. "}"))
      end
    elseif not target or b.t == "HorizontalRule" then
      -- Title-block fields are typeset on the cover; rules only separate the web version.
    elseif b.t == "Header" then
      local walked = pandoc.Inlines(b.content)
      target:insert(raw("\\subsectionhead{" .. inlines_tex(walked) .. "}"))
    elseif b.t == "OrderedList" and zone == "references" then
      target:insert(reference_list(b))
    else
      local kind, number, text, source = caption_parts(b)
      local image = b.t == "Figure" and b.content[1].content[1]
        or (b.t == "Para" and #b.content == 1 and b.content[1].t == "Image" and b.content[1])
      if image then
        local k, num, cap = caption_parts(blocks[i + 1])
        assert(k == "Figure", "figure without a numbered caption: " .. image.src)
        check_number(k, num)
        target:insert(figure_tex(image, num, cap))
        i = i + 1
      elseif kind == "Table" then
        check_number(kind, number)
        target:insert(included_table(assert(source, "table caption has no source"), number, text))
      else
        for _, step in ipairs(body_filter) do b = pandoc.Blocks({ b }):walk(step)[1] end
        if zone == "abstract" and pandoc.utils.stringify(b):match("^Keywords:") then
          doc.meta.keywords = pandoc.MetaString((pandoc.utils.stringify(b):gsub("^Keywords:%s*", "")))
          target:insert(raw("\\vspace{8pt}\\noindent"))
        end
        target:insert(b)
      end
    end
    i = i + 1
  end
  doc.meta.frontmatter = pandoc.MetaBlocks(front)
  doc.blocks = body
  return doc
end
