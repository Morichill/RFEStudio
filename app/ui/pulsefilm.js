import {$,csv,esc,table} from './common.js'

import './stark.js'
import {standardControls} from './spectralStandard.js'
import {parseDCS} from './dcs.js'
import {ensemble} from './ensemble.js'
import {lxControls} from './lxcat.js'

const opts=[
 ['shots','Импульсов',3,1,32,1],['gap_ns','Пауза после расчёта, нс',.05,0,1e12],['gap_step_ns','Макс. шаг факела в паузе, нс',.01,1e-6,1e3],
 ['period_ns','Период на общей шкале, нс',.05,0,1e9],
 ['regrid_ns','Интервал AMR в паузе, нс',.01,1e-6,1e6],
 ['probe_Vm','Начальная волна Максвелла, В/м',0,0,1e7],
 ['em_steps','Подшаги поля за шаг газа',2,1,64,1],
 ['pml','Толщина PML, базовых ячеек · 0 выкл.',1,0,64,1],
 ['ppc','Электронов PIC на лист · чётное',8,2,64,2],
 ['pic_K','Начальная T электронов PIC, К',300,0,1e6],
 ['seed_ne','Начальная nₑ PIC, м⁻³ · 0 из факела',0,0,1e27],
 ['ion_u','Масса иона, а.е.м.',40,1,300],['ion_K','Начальная T ионов, К',300,0,1e7],
 ['z_max','Максимальный заряд иона',1,1,4,1],
 ['excited_fraction','Доля возбуждённых нейтралов',0,0,1],
 ['cr_transition','Переход CR для первого газа · нумерация с 1, 0 выкл.',0,0,256,1],
 ['g_ratio','Веса уровней g₀/g₁',1,1e-6,1e6],
 ['opal_eV','Ширина спектра вторичных, эВ · 0 поровну',0,0,1e5],
 ['ln_lambda','Кулоновский логарифм',8,1,40],
 ['gauss_steps','Коррекции Гаусса за шаг PIC',0,0,64,1],
 ['pic_slots','Мест на пару с учётом вторичных',8,2,16,1],
 ['pic_initial_seed','Инициализация электронов PIC · seed',271828,0,2147483647,1],
 ['pic_seed','Начальное число PIC-MCC',271828,0,2147483647,1],
 ['neutral_m3','Нейтралы, м⁻³',1e23,0,1e29],
 ['elastic_m2','Рассеяние e⁻, м²',1e-20,0,1e-14],
 ['cx_m2','Перезарядка, м²',1e-19,0,1e-14],
 ['impact_m2','Ионизация выше порога, м²',1e-20,0,1e-14],
 ['threshold_eV','Порог ионизации, эВ',15,.01,1e4],
 ['alpha_m3s','Рекомбинация, м³/с',1e-13,0,1e-8],
 ['relax_ns','Релаксация тепла, нс',100,1e-4,1e12],
 ['bins','Размерных фракций',8,3,16,1],['tracers','Пробных частиц',24,0,128,1],
 ['screen_nm','Экранирование, нм · 0 без поля взвеси',1,0,1e6],
 ['sinter_Hz','Частота спекания, 1/с',1e11,0,1e16],
 ['activation_eV','Барьер спекания, эВ',.4,0,30],
 ['fracture_Jkg','Порог дробления, Дж/кг',3e6,1,1e12]
]

export function seriesInput(cfg,val,check){
 const s=cfg.series
 return `${check('series','Серия импульсов · рост и оптическая обратная связь',s)}
 <fieldset id="ap-series-fields">
 <p>При одном импульсе доступны фракции, собственное поле и траектории. В серии сохраняются мишень, остаточное тепло и осадок. В режиме непрерывного факела газ и взвесь продолжают движение в паузе. Без него факел очищается. До 4096 шагов на паузу.</p>
 ${check('continue','Сохранять факел между импульсами',s?s.continue_plume:true)}
 ${check('feedback','Обратное влияние взвеси на газ и нагрев при торможении',s?s.feedback:true)}
 ${check('burst','Общая временная шкала · перекрывающиеся импульсы',s?.burst)}
 <small>Период задаёт сдвиг стартов, 0 означает одновременное воздействие. По умолчанию складываются интенсивности. На общей шкале нет отдельных пауз, охлаждение задаётся после всей серии. В таблице одна строка за серию.</small>
 ${check('coherent','Когерентная интерференция · общая шкала',s?.coherent)}
 <label>Фазы в общей плоскости, ° <input id="ap-phase_deg" placeholder="0 90 180" value="${esc(s?.phase_deg?.join(' ')||'')}"></label>
 <label>Углы линейной поляризации, ° <input id="ap-polar_deg" placeholder="0 0 0" value="${esc(s?.polar_deg?.join(' ')||'')}"></label>
 <small>По одному значению на импульс. Пустые поля задают нули. Фазы уже учитывают оптическую задержку. При когерентном сложении энергия на входе может измениться.</small>
 ${check('backheat','Нагрев мишени излучением в паузе при сохранении факела',s?.backheat)}
 ${check('recycle','Возвращать пар покрытия в факел',s?.recycle)}
 ${check('separate','Собственные скорости фракций · требуется обратное влияние',s?.separate)}
 ${check('em','Самосогласованные поля E и B · нужны скорости фракций и зарядка',s?.em)}
 ${check('maxwell','Максвелл — Друде 3D · динамические поля факела',s?.maxwell)}
 <small>Включите обратное влияние, отдельные скорости, зарядку и поля E и B. По умолчанию решается периодическая волновая задача для тока взвеси и электронов. Пробная волна имеет длину расчётной области по z. Лазер задаётся отдельно огибающей.</small>
 ${check('leaf_wave','Максвелл на листьях AMR · открытые границы и PML',s?.leaf_wave)}
 ${check('pic','Электроны PIC вместо тока Друде · только с AMR',s?.pic)}
 <small>Для AMR включите динамику Максвелла. Начните с 10 фс, без паузы и остывания. Шаг ограничен скоростью света. PML занимает края внутри области. Без подвижных ионов фон неподвижен.</small>
 ${check('ions','Подвижные ионы · нужен PIC',s?.ions)}
 ${check('mcc','PIC-MCC · столкновения, ионизация и рекомбинация · нужны ионы',s?.mcc)}
 ${check('coulomb','Кулоновские столкновения e–e, e–i и i–i · нужны ионы',s?.coulomb)}
 ${check('local_pairs','Рекомбинация со случайным ионом листа · PIC-MCC',s?.local_pairs)}
 ${check('pic_heat','Передача энергии PIC газу и поверхности мишени · PIC-MCC',s?.pic_heat)}
 ${lxControls}
 <details><summary>Смесь ионов и баланс энергии</summary>
 <label>Имя, масса в а.е.м., относительная доля и Z через пробел · один сорт на строку
 <textarea id="ap-species" rows="4" placeholder="A 4 3 1&#10;B 40 1 2">${esc((s?.species||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <small>До четырёх сортов. Нужно по две частицы на сорт, Z не выше заданного максимума. Пустое поле оставляет один сорт. Без строк нейтралов ионизация создаёт первый сорт. Для своих ступеней допишите три пары «порог в эВ сечение в м²» от +1 до +4. Они заменят общие таблицы ионов этого сорта.</small>
 <label>Нейтралы в порядке ионов · одна строка на сорт
 <textarea id="ap-neutral_gases" rows="4" placeholder="5e25 2e-20 1e-20 5 1e-16 4e-16 2e-16 0.005 0.4 0.5&#10;6e25 2e-20 2e-20 6 1e-16 3e-16 4e-16 0.008 0.1 0.7">${esc((s?.neutral_gases||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <small>Для каждого газа задайте через пробел концентрацию (м⁻³), сечения упругого рассеяния и ионизации электронами, порог (эВ), сечение перезарядки, упругое и неупругое сечения для ионов, потери (эВ), долю возбуждённых атомов и g₀/g₁. Все сечения в м². Для обмена между нейтралами допишите температуру (К), упругое и неупругое сечения, потери (эВ). Таблицы назначаются в разделе LXCat.</small>
 <label>Раздельный перенос · начальные скорости газов vx vy vz, м/с
 <textarea id="ap-gas_velocity" rows="2" placeholder="300 0 0&#10;-100 0 20">${esc((s?.gas_velocity||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <label>Переходы нейтральных газов · № газа, нижний и верхний уровни в см⁻¹, gₗ gᵤ, A в с⁻¹, Ω
 <textarea id="ap-gas_lines" rows="4" placeholder="1 0 8000 1 3 1e8 200&#10;1 0 12000 1 5 2e8 250&#10;2 0 10000 1 3 1e8 210&#10;2 10000 15000 3 5 1e8 400">${esc((s?.gas_lines||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 ${check('gas_motion','Движущиеся атомы · тепловая скорость и дрейф при обмене с PIC',s?.gas_motion)}
 ${check('gas_feedback','Ионизация, возврат атомов и обмен импульсом с PIC · нужны подвижные ионы',s?.gas_feedback)}
 <label>Повторное поглощение · сечения в м² по порядку строк CR
 <input id="ap-gas_opacity" placeholder="1e-20 1e-19 2e-20 3e-19" value="${esc(s?.gas_opacity?.join(' ')||'')}"></label>
 ${check('gas_auto','Автоширины · температура газа и времена жизни уровней',s?.gas_auto)}
 ${check('gas_local','Пересчитывать профиль в каждой ячейке AMR',s?.gas_local)}
 ${check('gas_adaptive','Расширять спектральные окна при нагреве и дрейфе',s?.gas_adaptive)}
 <label>Автоподбор числа узлов · верхний предел<select id="ap-gas_max_nodes">${[0,17,33,65].map(n=>`<option value="${n}" ${n===(s?.gas_max_nodes??0)?'selected':''}>${n||'Выключен'}</option>`).join('')}</select></label>
 ${check('gas_independent','Подбирать число узлов отдельно для каждой линии',s?.gas_independent)}
 <small>Задайте начальное число узлов ниже предела и включите расширение окон. Память резервируется по верхнему пределу.</small>
 ${check('gas_local_te','Температура электронов по ячейкам · вычесть дрейф PIC',s?.gas_local_te)}
 ${check('gas_tensor','Тензор температуры, анизотропия и погрешность PIC',s?.gas_tensor)}
 ${check('gas_eedf_cr','Связать ФРЭЭ с населённостями CR вместо случайных переходов PIC',s?.gas_eedf_cr)}
 <label>Допуск ошибки энергии CR · доля запаса, 0 выкл.<input id="ap-gas_cr_energy_tol" type="number" step="any" min="0" max="1" value="${esc(s?.gas_cr_energy_tol??0)}"></label>
 ${check('gas_cr_components','Проверять ошибку энергии отдельно для каждого газа',s?.gas_cr_components)}
 <label>Допуски по газам · доли запаса в порядке смеси<input id="ap-gas_energy_tols" placeholder="0.0008 0.0012" value="${esc((s?.gas_energy_tols||[]).join(' '))}"></label>
 <small>Пустое поле применяет общий допуск. Суммарная ошибка всегда проверяется по общему допуску.</small>
 ${check('gas_amr_wls','Взвешенный МНК для линейной реконструкции AMR',s?.gas_amr_wls)}
 ${check('gas_leaf_rates','Доля отклонений по листьям · последний шаг CR',s?.gas_leaf_rates)}
 <label>Таблица корреляции · E (эВ), средний косинус<textarea id="ap-gas_corr_table" placeholder="5 -0.8&#10;20 -0.3&#10;50 0.25">${esc((s?.gas_corr_table||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <label>Таблицы по газам · № газа, E (эВ), средний косинус<textarea id="ap-gas_corr_gases" placeholder="1 5 -0.8&#10;1 50 0.25&#10;2 5 -0.5&#10;2 50 0.1">${esc((s?.gas_corr_gases||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 ${check('gas_cov_spectrum','Усреднить спектральные профили по неопределённости центров линий',s?.gas_cov_spectrum)}
 <label>Реализаций спектра · 0 отключает ансамбль<input id="ap-gas_cov_samples" type="number" step="1" min="0" max="64" value="${esc(s?.gas_cov_samples??0)}"></label>
 <label>Начальное число ансамбля<input id="ap-gas_cov_seed" type="number" step="1" min="0" max="4294967295" value="${esc(s?.gas_cov_seed??271828)}"></label>
 <label>Спектрометр · начало, конец, число интервалов и σ (см⁻¹)<input id="ap-gas_cov_detector" placeholder="7900 8100 64 1.5" value="${esc((s?.gas_cov_detector||[]).join(' '))}"></label>
 <label>Измеренный спектр CSV<input type="file" id="ap-measured-file" accept=".csv,.tsv,.txt"></label><small id="ap-measured-status"></small>
 <label>Измерения · окно, границы в см⁻¹, фотоны и стандартная неопределённость<textarea id="ap-gas_measured_spectrum" rows="3">${esc((s?.gas_measured_spectrum||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <label>Стандартная неопределённость калибровки шкалы, см⁻¹<input id="ap-gas_detector_calibration_cm" type="number" min="0" step="any" value="${esc(s?.gas_detector_calibration_cm??0)}"></label>
 <label>Стандартная неопределённость наклона шкалы, ppm<input id="ap-gas_detector_slope_ppm" type="number" min="0" step="any" value="${esc(s?.gas_detector_slope_ppm??0)}"></label>
 <label>Опорное волновое число, см⁻¹ · по умолчанию середина диапазона<input id="ap-gas_detector_pivot_cm" type="number" min="0" step="any" value="${esc(s?.gas_detector_pivot_cm??'')}"></label>
 <label>Корреляция нуля и наклона шкалы<input id="ap-gas_detector_calibration_rho" type="number" min="-1" max="1" step="any" value="${esc(s?.gas_detector_calibration_rho??0)}"></label>
 <label>Корреляция шума соседних отсчётов<input id="ap-gas_detector_noise_rho" type="number" min="-0.99" max="0.99" step="any" value="${esc(s?.gas_detector_noise_rho??0)}"></label>
 ${standardControls}
 <label>Матрица ковариаций уровней · JSON<textarea id="ap-gas_cov_matrix" placeholder='{"levels":[[1,0],[1,8000]],"matrix":[[0.04,0.01],[0.01,0.01]]}'>${esc(s?.gas_cov_matrix?JSON.stringify(s.gas_cov_matrix):'')}</textarea></label>
 <label>Корреляция · E₀ g₀ E₁ g₁, энергии в эВ<input id="ap-gas_corr_curve" value="${esc((s?.gas_corr_curve||[]).join(' '))}"></label>
 <label>Ковариации · № перехода, u нижнего и верхнего уровней (см⁻¹), cov (см⁻²)<textarea id="ap-gas_line_cov">${esc((s?.gas_line_cov||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <label>Частичные ДС · E (эВ), угол (°), ДС (м²/ср)<textarea id="ap-gas_partial_dcs">${esc((s?.gas_partial_dcs||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <label>Импорт измерений · CSV без заголовка<input type="file" id="ap-partial-file" accept=".csv,.txt,.tsv"></label><small id="ap-partial-status"></small>
 ${check('gas_cr_map','Карта причин дробления шага CR · сумма по Z и 3D CSV',s?.gas_cr_map)}
 ${check('gas_amr_linear','Восстанавливать доли уровней линейно при дроблении AMR',s?.gas_amr_linear)}
 <label>Допуск ошибки населённостей CR · 0 без оценки<input id="ap-gas_cr_tol" type="number" min="0" max="1" step="any" value="${esc(s?.gas_cr_tol??0)}"></label>
 ${check('gas_cr_levels','Контролировать относительную ошибку каждого уровня',s?.gas_cr_levels)}
 <details><summary>Индивидуальные допуски уровней CR</summary>
 <label>№ газа · энергия уровня, см⁻¹ · относительный допуск<textarea id="ap-gas_cr_tolerances" rows="3" placeholder="1 8000 0.0001">${esc((s?.gas_cr_tolerances||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <small>Включите контроль каждого уровня. Для остальных уровней действует общий допуск.</small></details>
 ${check('gas_cr_mid','Пересчитывать ФРЭЭ между полушагами CR',s?.gas_cr_mid)}
 <small>Для пересчёта ФРЭЭ задайте любой из двух допусков выше нуля. Для избирательной поправки скоростей на полушаге включите также перераспределение энергии по сечениям. Редкие уровни могут потребовать меньшего шага газа.</small>
 <details><summary>Дифференциальные сечения PIC-MCC</summary>
 <label>Загрузить таблицу вместо текущей<input id="ap-dcs-file" type="file" accept=".txt,.csv,.tsv,.dat"></label>
 <label>№ газа · канал · эВ · угол, ° · dσ/dΩ, м²/ср · № перехода или два уровня в см⁻¹ (необязательно)<textarea rows="5" spellcheck="false" id="ap-gas_dcs">${esc((s?.gas_dcs||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <small>Каналы 1 — ионизация, 2 — возбуждение, 3 — девозбуждение, 4 — упругое. Для каждой пары нужны минимум две энергии и одинаковые углы от 0 до 180°. Вне диапазона действует значение g.</small>
 <label>Погрешность каждого уровня · см⁻¹<input id="ap-gas_level_uncertainty" type="number" min="0" step="any" value="${esc(s?.gas_level_uncertainty??0)}"></label>
 <label>Индивидуальные погрешности · газ, уровень и ± см⁻¹<textarea id="ap-gas_level_errors" rows="2" placeholder="1 8000 0.05">${esc((s?.gas_level_errors||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 ${check('gas_finite_mass','Конечная масса атома в MCC · углы в системе центра масс',s?.gas_finite_mass)}
 ${check('gas_ion_recoil','Отдача иона при ионизации двумя выходящими электронами',s?.gas_ion_recoil)}
 <label>Средний косинус угла между электронами · −1 встречные, 0 изотропно<input id="ap-gas_ion_cos" type="number" step="any" min="-1" max="0.99" value="${esc(s?.gas_ion_cos??-1)}"></label>
 ${check('gas_dcs_experiment','Проверить угловую сетку на измерениях NF₃ · 20–130°',s?.gas_dcs_experiment)}
 ${check('gas_dcs_exact','Точная выборка из линейных участков ДС без дробления',s?.gas_dcs_exact)}
 <small>При точной выборке уточнение сетки пропускается. Между узлами сечение линейно по cos θ.</small>
 ${check('gas_dcs_refine','Уточнять угловую сетку в интервалах с резким изменением ДС',s?.gas_dcs_refine)}
 <small>Для каналов 2 и 3 добавьте два столбца с нижним и верхним уровнями в см⁻¹ или один с номером строки от 1. В эталоне σmt два уровня также заменяют номер. При матричной связи ФРЭЭ–CR эти строки проверяются без дискретного рассеяния.</small>
 <label>Эталон σmt · газ, канал, № перехода (0 для всего канала), эВ, м²<textarea id="ap-gas_mt" rows="3" placeholder="1 4 0 2 1.2e-20">${esc((s?.gas_mt||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <small>Проверяем угловой момент с весом 1 − cos θ. Сравнение сеток выполняется при трёх и более углах.</small>
 <label>Допуск сравнения с интегральным сечением · доля<input id="ap-gas_dcs_tol" type="number" step="any" min="0" max="1" value="${esc(s?.gas_dcs_tol??.05)}"></label>
 ${check('gas_dcs_strict','Остановить расчёт при превышении допуска или отсутствии эталона',s?.gas_dcs_strict)}
 <small>По умолчанию результат сравнения виден в отчёте. Интегральные сечения не заменяются.</small>
 <small role="status" id="ap-dcs-status"></small></details>
 <label>Средний косинус рассеяния PIC-MCC · 0 прежний режим<input id="ap-gas_scatter_g" type="number" min="-0.99" max="0.99" step="any" value="${esc(s?.gas_scatter_g??0)}"></label>
 ${check('gas_cr_species','Раздельная отдача компонентам газа при обмене дрейфом',s?.gas_cr_species)}
 ${check('gas_cr_rate_recoil','Взвешивать раздельную отдачу по скоростям реакций ФРЭЭ',s?.gas_cr_rate_recoil)}
 ${check('gas_cr_drift','Обмен энергией дрейфа с газом в CR',s?.gas_cr_drift)}
 <label>Доля доступной энергии на подшаг CR · 0 без адаптации<input id="ap-gas_cr_fraction" type="number" min="0" max="1" step="0.05" value="${esc(s?.gas_cr_fraction??0)}"></label>
 ${check('gas_cr_selective','Перераспределять энергию по сечениям переходов CR',s?.gas_cr_selective)}
 ${check('gas_rates','Скорости реакций по локальной ФРЭЭ',s?.gas_rates)}
 <small>Включите локальную Tₑ или укажите границы энергий. Для скоростей используются все частицы без усреднения по интервалам. Оценки не добавляют повторных столкновений.</small>
 <label>Все электроны PIC · границы энергий, эВ<input id="ap-gas_eedf" placeholder="0.5 1 5 10 20" value="${esc((s?.gas_eedf||[]).join(' '))}"></label>
 <label>Интервал снимков · шаги газа<input id="ap-gas_sample" type="number" min="1" step="1" value="${esc(s?.gas_sample??1)}"></label>
 <small>Сохраняются начальное состояние и три последних снимка на сетках AMR. Пустое поле границ отключает спектр всех частиц.</small>
 <details id="ap-stark-panel"><summary>Таблицы STARK-B · электронное уширение</summary>
 <label>Номер линии CR для импорта<input id="ap-stark-line" type="number" value="1" min="1" max="16"></label>
 <label>Импорт для одной линии<input id="ap-stark-file" type="file" accept=".txt,.dat,.tsv,.csv,.ascii"></label>
 <small id="ap-stark-status" role="status">Одна плотность. Столбцы STARK-B 1, 5, 6, 7, 9 через табуляцию или N, λ, T, We и необязательный C. Импорт заменяет строки выбранной линии.</small>
 <label>Линия CR · N, см⁻³ · λ, Å · T, К · We, Å · C, Å·см⁻³
 <textarea id="ap-gas_stark" rows="4">${esc((s?.gas_stark||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <label>Температура электронов, К · 0 для оценки по PIC<input id="ap-gas_te_K" type="number" min="0" step="any" value="${esc(s?.gas_te_K??0)}"></label>
 <small>Для табличных линий обнулите ручное уширение Штарка. Вне таблицы берётся ближайшая граница. Сверьте переход и условия применимости в <a href="https://stark-b.obspm.fr/index.php/description" target="_blank" rel="noopener">STARK-B</a>.</small>
 </details>
 <label>Уширение по линиям · сечение дефазировки, м² и γ Штарка, см⁻¹ при nₑ = 10²² м⁻³
 <textarea id="ap-gas_broadening" rows="2" placeholder="2e-19 0.001">${esc((s?.gas_broadening||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <small>Включите автоширины. Для одного теплового и естественного уширения оставьте таблицу пустой и не задавайте добавочные σ и γ.</small>
 <small>Для автоматического расчёта заполните пиковые сечения. Пустые σ и γ дают только тепловое и естественное уширение. Введённые ширины добавляются к расчётным.</small>
 <label>Перекрытие линий · σ по строкам CR, см⁻¹
 <input id="ap-gas_widths" placeholder="600 650 700 450" value="${esc(s?.gas_widths?.join(' ')||'')}"></label>
 <div class="spectralOptions">
 <strong>Спектральный перенос</strong>
 <label>Профиль Фойгта · полуширины γ, см⁻¹
 <input id="ap-gas_gamma" placeholder="100 200 150 80" value="${esc(s?.gas_gamma?.join(' ')||'')}"></label>
 <small>По одному γ на переход. Оставьте пустым для гауссовых линий.</small>
 <label>Память частоты · от 0 до 1<input id="ap-gas_prd" type="number" min="0" max="1" step="any" value="${esc(s?.gas_prd??0)}"></label>
 <label>Время корреляции, нс · 0 для одного шага<input id="ap-gas_memory_ns" type="number" min="0" step="any" value="${esc(s?.gas_memory_ns??0)}"></label>
 <small>0 — полное перераспределение. 1 — сохранение частоты для поглощений предыдущего шага в той же линии.</small>
 ${check('gas_doppler','Доплеровский сдвиг по скорости газа',s?.gas_doppler)}
 <label>Угловая корреляция<input id="ap-gas_angle" type="number" step="any" min="-1" max="1" value="${esc(s?.gas_angle??0)}"></label>
 <small>−1 — назад, 0 — изотропно, +1 — вперёд. Нужна ненулевая память частоты. При адаптации сетки память переносится вместе с газом.</small>
 <label>Начальные узлы на профиль<select id="ap-gas_nodes">${[9,17,33].map(n=>`<option ${n===(s?.gas_nodes??17)?'selected':''}>${n}</option>`).join('')}</select></label>
 </div>
 <label>Каскады рекомбинации · № газа, уровень в см⁻¹, доля
 <textarea id="ap-gas_cascade" rows="2" placeholder="1 12000 0.4&#10;2 15000 0.6">${esc((s?.gas_cascade||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <small>Неуказанная доля возвращается на основной уровень. Для каскада нужен путь распада к нему в таблице CR.</small>
 <label>Поглощение континуума · сечения по газам, м²
 <textarea id="ap-gas_continuum" rows="2" placeholder="1e-20 2e-20&#10;3e-20 0">${esc((s?.gas_continuum||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>

 <label>Фотоионизация основного уровня · сечения по газам, м²
 <textarea id="ap-gas_photo" rows="2" placeholder="0 1e-20&#10;0 0">${esc((s?.gas_photo||[]).map(x=>x.join(' ')).join('\n'))}</textarea></label>
 <label>Границы энергии фотоэлектронов, эВ<input id="ap-gas_photo_edges" placeholder="0.1 0.5 1 2" value="${esc((s?.gas_photo_edges||[]).join(' '))}"></label>
 <small>Границы включают раздельное рождение пар PIC по ветвям. Может потребоваться больше слотов. Пустое поле сохраняет усреднение.</small>
 <small>Для каждого канала континуума строки соответствуют каскадам, столбцы газам. Первый канал нагревает газ, второй создаёт пары PIC выше порога. Пустая таблица отключает канал.</small>
 <small>Пустое поле сечения линии означает свободный выход линейчатого излучения без спектральной сетки. Введите одно эффективное сечение на переход. Укажите 0 для прозрачной линии. В режиме истощения ионизация расходует атомы основного уровня. Если запас меньше веса макрочастицы, событие отклоняется.</small>
 <small>Любая из этих таблиц включает отдельные жидкости. Включите передачу тепла и поставьте 0 для одиночного перехода CR. Нумерация газов с 1. Таблица линий заменяет возбуждение LXCat. Начальная возбуждённая доля относится к первому возбуждённому уровню. Пустые скорости означают покой.</small>
 <small>Для связи с CR укажите номер перехода нейтрала из списка спектральных линий, включите кинетику уровней и назначьте газу 1 таблицу возбуждения с тем же порогом.</small>
 ${check('closed_energy','Общий баланс мишени, газа, PIC и излучения · нужны теплообмен и проекция',s?.closed_energy)}
 ${check('dense_pairs','Экранирование и блокировка Паули · нужны кулоновские пары',s?.dense_pairs)}
 ${check('face_ampere','Закон Ампера на гранях · поддерживает PML, задайте 0 коррекций Гаусса',s?.face_ampere)}
 ${check('energy_projection','Согласовать энергию поля и электронов · нужны токи на гранях',s?.energy_projection)}
 <small>Проекция сохраняет импульс электронов и останавливает расчёт при поправке свыше 5% их тепловой энергии за синхронизацию. Для диагностики сначала отключите её. Для девозбуждения задайте таблицу возбуждения, долю и отношение весов уровней.</small></details>
 <details><summary>Последовательная ионизация · Z от 1 до 4</summary>
 <small>При Z выше 1 используется локальный подбор пар. Таблицы LXCat заменяют значения соответствующей ступени. Без таблиц и с нулевыми сечениями повышения заряда нет.</small>
 <label>Пороги 1→2, 2→3, 3→4, эВ<input id="ap-ion_thresholds" value="${esc((s?.ion_thresholds||[30,50,80]).join(' '))}"></label>
 <label>Сечения выше порога, м²<input id="ap-ion_cross" value="${esc((s?.ion_cross||[0,0,0]).join(' '))}"></label></details>
 ${check('field_amr','Уточнять AMR по фронту поля и дебаевской длине',s?.field_amr)}
 <small>Сечения, концентрация нейтралов и коэффициент рекомбинации — учебный пример. Подберите их для своего газа. При выборе GPU частицы остаются в видеопамяти. Нужны OpenCL FP64 и 64-битные атомарные операции.</small>
 ${check('wall_diffusion','Диффузионное сопротивление у подложки · отдельные скорости',s?.wall_diffusion)}
 ${check('wall_fitted','Экспоненциальный профиль у стенки и подшаги · нужна диффузия',s?.wall_fitted)}
 ${check('gpu_field','Пуассон в видеопамяти при выборе GPU',s?.gpu_field)}
 <div class="ls-params">${opts.map(([key,name,x,lo,hi,step])=>val('film-'+key,name,s?.[key]??x,lo,hi,step)).join('')}</div>
 <label>Множители мощности через пробел · пусто для одинаковых импульсов
 <input id="ap-powers" placeholder="1 0.001 0.0001" value="${esc(s?.powers?.join(' ')||'')}"></label>
 <small>Пример задаёт сильный импульс и два слабых зондирующих. В обычном режиме оптика обновляется после каждого импульса. На общей шкале коэффициенты лазера пересчитываются при изменении слоя, полный спектр и дополнительная проверка MEEP доступны в конце серии.</small></fieldset>`
}

export function readSeries(c,read){
 if(!c.nano||!$('ap-series').checked)return
 const s=c.series=Object.fromEntries(opts.map(([key])=>[key,read('film-'+key)]))
 s.continue_plume=$('ap-continue').checked
 s.feedback=$('ap-feedback').checked
 for(const key of ['burst','backheat','recycle','separate','em','gpu_field','coherent','maxwell','leaf_wave','pic','wall_diffusion','ions','mcc','coulomb','local_pairs','pic_heat','gas_feedback','gas_motion','gas_doppler','gas_auto','gas_local','gas_adaptive','gas_local_te','gas_tensor','gas_rates','gas_eedf_cr','gas_cr_drift','gas_cr_species','gas_cr_rate_recoil','gas_dcs_strict','gas_finite_mass','gas_ion_recoil','gas_amr_wls','gas_cov_spectrum','gas_leaf_rates','gas_cr_map','gas_dcs_experiment','gas_dcs_exact','gas_cr_components','gas_amr_linear','gas_dcs_refine','gas_cr_mid','gas_cr_levels','gas_cr_selective','gas_independent','closed_energy','dense_pairs','face_ampere','energy_projection','field_amr','wall_fitted'])s[key]=$('ap-'+key).checked
 const species=$('ap-species').value.trim()
 if(species)s.species=species.split(/\n+/).map(line=>{
  const [name,...v]=line.trim().split(/\s+/)
  if(![3,9].includes(v.length)||!v.map(Number).every(Number.isFinite))throw Error('Введите имя, массу, пропорцию и заряд иона.')
  return [name,...v.map(Number)]
 })
 for(const [name,width] of [['gas_velocity',3],['gas_lines',7],['gas_cascade',3],['gas_partial_dcs',3],['gas_line_cov',4],['gas_corr_table',2],['gas_measured_spectrum',5],['gas_corr_gases',3]]){
  const rows=$('ap-'+name).value.trim()
  if(rows)s[name]=rows.split(/\n+/).map(line=>{
   const values=line.trim().split(/\s+/).map(Number)
   if(values.length!==width||!values.every(Number.isFinite))throw Error('Проверьте таблицу газа. Чисел в строке '+width)
   return values
  })
 }
 const opacity=$('ap-gas_opacity').value.trim()
 if(opacity){
  s.gas_opacity=opacity.split(/\s+/).map(Number)
  if(s.gas_opacity.length!==s.gas_lines?.length||!s.gas_opacity.every(x=>Number.isFinite(x)&&x>=0&&x<=1e-12))throw Error('Задайте сечение от 0 до 10⁻¹² м² для каждой строки CR.')
 }
 if(s.gas_motion&&!s.gas_feedback)throw Error('Для движущихся атомов включите обмен импульсом с PIC.')
 const widths=$('ap-gas_widths').value.trim()
 if(s.gas_auto){
  if(!s.gas_opacity?.length||s.gas_opacity.length>16)throw Error('Для автоширин задайте до 16 линий и их сечения.')
  s.gas_nodes=Number($('ap-gas_nodes').value)
 }
 if(widths){
  s.gas_widths=widths.split(/\s+/).map(Number)
  s.gas_nodes=Number($('ap-gas_nodes').value)
  if(s.gas_widths.length!==s.gas_opacity?.length||s.gas_widths.length>16||!s.gas_widths.every((x,i)=>(x>0||s.gas_auto&&x===0)&&4*x<s.gas_lines[i][2]-s.gas_lines[i][1]))throw Error('Для каждой из максимум 16 строк задайте сечение и σ меньше четверти волнового числа.')
 }
 const gamma=$('ap-gas_gamma').value.trim(), memory=Number($('ap-gas_prd').value)
 if(gamma){
  s.gas_gamma=gamma.split(/\s+/).map(Number)
  if(s.gas_gamma.length!==(s.gas_auto?s.gas_lines?.length:s.gas_widths?.length)||!s.gas_gamma.every(x=>Number.isFinite(x)&&x>=0))throw Error('Укажите неотрицательные γ по числу строк σ.')
 }
 if(!(memory>=0&&memory<=1))throw Error('Память частоты задаётся от 0 до 1.')
 if(memory)s.gas_prd=memory
 const angle=Number($('ap-gas_angle').value)
 if(!Number.isFinite(angle)||Math.abs(angle)>1||angle&&!memory)throw Error('Для корреляции от −1 до 1 включите память частоты.')
 if(angle)s.gas_angle=angle
 if((s.gas_doppler||memory)&&!widths&&!s.gas_auto)throw Error('Для сдвига и памяти частоты заполните сечения и σ.')
 if(s.gas_cascade&&!s.gas_feedback)throw Error('Для каскадов включите возврат атомов.')
 const gas=$('ap-neutral_gases').value.trim()
 if(gas){
  s.neutral_gases=gas.split(/\n+/).map(line=>{
   const v=line.trim().split(/\s+/).map(Number)
   if(![10,14].includes(v.length)||!v.every(Number.isFinite))throw Error('Проверьте 10 или 14 чисел для каждого газа.')
   return v
  })
  s.neutral_tables=$('lx-list').gasTables().slice(0,s.neutral_gases.length)
 }
 const cap=Number($('ap-gas_max_nodes').value)
 if(cap){
  if(!s.gas_adaptive||cap<=s.gas_nodes)throw Error('Для автоузлов включите расширение и задайте предел выше начального числа узлов.')
  s.gas_max_nodes=cap
 }
 if(s.gas_independent&&!cap)throw Error('Для независимых сеток задайте верхний предел узлов.')
 const eedf=$('ap-gas_eedf').value.trim()
 s.gas_cr_tol=Number($('ap-gas_cr_tol').value)
 s.gas_cr_energy_tol=Number($('ap-gas_cr_energy_tol').value)
 if(!(s.gas_cr_energy_tol>=0&&s.gas_cr_energy_tol<=1))throw Error('Допуск ошибки энергии должен быть от 0 до 1.')
 const limits=$('ap-gas_energy_tols').value.trim()
 if(limits){
  s.gas_energy_tols=limits.split(/[,;\s]+/).map(Number)
  if(!s.gas_cr_components||s.gas_energy_tols.some(x=>!(x>0&&x<=1)))throw Error('Для каждого газа задайте положительный допуск до 1 и включите покомпонентный контроль.')
 }
 s.gas_level_uncertainty=Number($('ap-gas_level_uncertainty').value)
 if(!(s.gas_level_uncertainty>=0&&s.gas_level_uncertainty<=1e9))throw Error('Проверьте погрешность уровней в см⁻¹.')
 const errors=$('ap-gas_level_errors').value.trim()
 if(errors)s.gas_level_errors=errors.split(/\n+/).map(line=>{
  const row=line.trim().split(/[,;\s]+/).map(Number)
  if(row.length!==3||!row.every(Number.isFinite)||row[2]<0)throw Error('Для погрешности укажите газ, уровень и полуширину окна в см⁻¹.')
  return row
 })
 const samples=$('ap-gas_cov_samples').valueAsNumber
 const covSeed=$('ap-gas_cov_seed').valueAsNumber
 if(!Number.isInteger(samples)||samples<0||samples===1||samples>64||!Number.isInteger(covSeed)||covSeed<0||covSeed>4294967295)throw Error('Проверьте число реализаций и начальное число спектрального ансамбля.')
 if(samples){s.gas_cov_samples=samples;s.gas_cov_seed=covSeed}
 const detector=$('ap-gas_cov_detector').value.trim()
 if(detector)s.gas_cov_detector=detector.split(/\s+/).map(Number)
 const calibration=$('ap-gas_detector_calibration_cm').valueAsNumber
 if(!Number.isFinite(calibration)||calibration<0)throw Error('Проверьте неопределённость калибровки шкалы.')
 if(calibration)s.gas_detector_calibration_cm=calibration
 for(const [key,min,max] of [['gas_detector_slope_ppm',0,1e6],['gas_detector_pivot_cm',0,1e9],
  ['gas_detector_calibration_rho',-1,1],['gas_detector_noise_rho',-.99,.99]]){
  const field=$('ap-'+key)
  if(field.value==='')continue
  const x=field.valueAsNumber
  if(!Number.isFinite(x)||x<min||x>max)throw Error('Проверьте параметры корреляции и наклона спектрометра.')
  if(x||key==='gas_detector_pivot_cm')s[key]=x
 }
 const matrix=$('ap-gas_cov_matrix').value.trim()
 if(matrix){
  try{s.gas_cov_matrix=JSON.parse(matrix)}
  catch{throw Error('Проверьте JSON матрицы ковариаций.')}
 }
 const curve=$('ap-gas_corr_curve').value.trim()
 if(curve)s.gas_corr_curve=curve.split(/\s+/).map(Number)
 s.gas_ion_cos=$('ap-gas_ion_cos').valueAsNumber
 const corr=Math.abs(s.gas_ion_cos)
 if(s.gas_ion_cos!==-1&&(!s.gas_ion_recoil||!(corr===0||corr>=1e-6&&corr<=.99)))throw Error('Для корреляции включите отдачу при ионизации. Допустимы −1, 0 или 0,000001 ≤ |g| ≤ 0,99.')
 if(s.gas_cr_map&&!s.gas_eedf_cr)throw Error('Для карты дробления включите связь ФРЭЭ с CR.')
 if(s.gas_dcs_experiment&&!s.mcc)throw Error('Для контрольной таблицы NF₃ включите MCC.')
 if(s.gas_ion_recoil&&!s.gas_finite_mass)throw Error('Для отдачи при ионизации включите конечную массу атома.')
 if(s.gas_finite_mass&&!(s.mcc&&s.gas_feedback))throw Error('Для конечной массы включите MCC и обратную связь газа.')
 if(s.gas_cr_components&&!s.gas_cr_energy_tol)throw Error('Для покомпонентного контроля задайте допуск энергии.')
 if(s.gas_amr_linear&&!s.gas_eedf_cr)throw Error('Для линейного переноса включите связь ФРЭЭ с CR.')
 if(s.gas_cr_mid&&!s.gas_cr_tol&&!s.gas_cr_energy_tol)throw Error('Для пересчёта ФРЭЭ задайте допуск населённостей или энергии.')
 if(s.gas_cr_levels&&!s.gas_cr_tol)throw Error('Для контроля уровней задайте допуск населённостей.')
 const mt=$('ap-gas_mt').value.trim()
 if(mt)s.gas_mt=mt.split(/\n+/).map(line=>{
  const row=line.trim().split(/[,;\s]+/).map(Number)
  if(![5,6].includes(row.length)||!row.every(Number.isFinite))throw Error('Для σmt укажите газ, канал, переход, эВ и м².')
  return row
 })
 if(s.gas_cr_species&&!s.gas_cr_drift)throw Error('Для раздельной отдачи включите обмен энергией дрейфа.')
 if(s.gas_cr_rate_recoil&&!s.gas_cr_species)throw Error('Для взвешивания по скоростям реакций включите раздельную отдачу.')
 const tols=$('ap-gas_cr_tolerances').value.trim()
 if(tols){
  if(!s.gas_cr_levels)throw Error('Включите контроль каждого уровня CR.')
  s.gas_cr_tolerances=tols.split(/\n+/).map(line=>{
   const row=line.trim().split(/\s+/).map(Number)
   if(row.length!==3||!Number.isInteger(row[0])||!(row[1]>=0&&row[2]>=1e-15&&row[2]<=1))throw Error('Проверьте номер газа, энергию и допуск уровня CR.')
   return row
  })
 }
 s.gas_dcs_tol=Number($('ap-gas_dcs_tol').value)
 if(!(s.gas_dcs_tol>=0&&s.gas_dcs_tol<=1))throw Error('Допуск сравнения сечений должен быть от 0 до 1.')
 if($('ap-gas_dcs').value.trim()){
  if(!s.mcc)throw Error('Для дифференциальных сечений включите MCC.')
  s.gas_dcs=parseDCS($('ap-gas_dcs').value)
 }
 s.gas_scatter_g=Number($('ap-gas_scatter_g').value)
 if(!(s.gas_cr_tol>=0&&s.gas_cr_tol<=1))throw Error('Допуск ошибки CR должен быть от 0 до 1.')
 if(s.gas_cr_drift&&!s.gas_feedback)throw Error('Для обмена дрейфом включите обратную связь газа.')
 if(s.gas_scatter_g&&(!s.mcc||Math.abs(s.gas_scatter_g)>.99||Math.abs(s.gas_scatter_g)<1e-6))throw Error('Для MCC укажите 0 или 0,000001 ≤ |g| ≤ 0,99.')
 s.gas_cr_fraction=Number($('ap-gas_cr_fraction').value)
 if(!(s.gas_cr_fraction>=0&&s.gas_cr_fraction<=1))throw Error('Доля энергии CR должна быть от 0 до 1.')
 if((s.gas_cr_fraction||s.gas_cr_selective||s.gas_cr_energy_tol||s.gas_cr_tol||s.gas_cr_drift)&&!s.gas_eedf_cr)throw Error('Для адаптации и перераспределения включите связь ФРЭЭ с CR.')
 if(s.gas_eedf_cr&&(!s.gas_rates||!s.gas_lines?.length))throw Error('Для связи ФРЭЭ с CR включите расчёт скоростей и задайте линии газа.')
 if((s.gas_tensor||s.gas_rates)&&!eedf&&!s.gas_local_te)throw Error('Включите локальную Tₑ или задайте границы ФРЭЭ.')
 if(eedf)s.gas_eedf=eedf.split(/\s+/).map(Number)
 if(eedf||s.gas_local_te)s.gas_sample=Number($('ap-gas_sample').value)
 const stark=$('ap-gas_stark').value.trim(),te=Number($('ap-gas_te_K').value)
 if(stark)s.gas_stark=stark.split(/\n+/).map(r=>r.trim().split(/\s+/).map(Number))
 if(te&&s.gas_local_te)throw Error('Обнулите фиксированную температуру для расчёта Tₑ по ячейкам.')
 if(te)s.gas_te_K=te
 if(te&&!stark)throw Error('Загрузите таблицу STARK-B или обнулите температуру электронов.')
 if((stark||s.gas_adaptive)&&!s.gas_local)throw Error('Для STARK-B и адаптации включите локальные профили.')
 const edges=$('ap-gas_photo_edges').value.trim()
 if(edges)s.gas_photo_edges=edges.split(/\s+/).map(Number)
 const lifetime=Number($('ap-gas_memory_ns').value)
 if(!(lifetime>=0&&lifetime<=1e15)||lifetime&&!memory)throw Error('Для длительной памяти задайте ненулевую долю PRD и положительное время.')
 if(lifetime)s.gas_memory_ns=lifetime
 if(s.gas_local&&!s.gas_auto)throw Error('Для локальных профилей включите автоширины.')
 for(const key of ['gas_continuum','gas_photo','gas_broadening']){
  const input=$('ap-'+key).value.trim()
  if(!input)continue
  const rows=s[key]=input.split(/\n+/).map(row=>row.trim().split(/\s+/).map(Number))
  if(key==='gas_broadening'){
   if(!s.gas_local||rows.length!==s.gas_lines?.length||!rows.every(r=>r.length===2&&r[0]>=0&&r[0]<=1e-12&&r[1]>=0&&r[1]<=1e6))
    throw Error('Для локального уширения укажите два неотрицательных коэффициента на каждую линию.')
  }else if(rows.length!==s.gas_cascade?.length||rows.length>16||
     !rows.every(r=>r.length===s.neutral_gases?.length&&r.every(x=>x>=0&&x<=1e-12)))
   throw Error('Континуум требует до 16 строк, по числу каскадов, и по одному сечению на газ.')
 }
 const tables=$('lx-list').selectedTables()
 if(Object.keys(tables).length)s.lxcat=tables
 for(const key of ['ion_thresholds','ion_cross']){
  s[key]=$('ap-'+key).value.trim().split(/\s+/).map(Number)
  if(s[key].length!==3||!s[key].every(Number.isFinite))throw Error('Для трёх ступеней задайте три числа через пробел.')
 }
 if(s.coherent){
  for(const key of ['phase_deg','polar_deg']){
   const raw=$('ap-'+key).value.trim()
   s[key]=raw?raw.split(/\s+/).map(Number):Array(s.shots).fill(0)
   if(s[key].length!==s.shots||!s[key].every(Number.isFinite))throw Error('Укажите по одному углу на импульс.')
  }
 }
 if($('ap-powers').value.trim()){
  s.powers=$('ap-powers').value.trim().split(/\s+/).map(Number)
  if(s.powers.length!==s.shots||!s.powers.every(x=>x>=1e-8&&x<=100))throw Error('Укажите по одному множителю мощности от 10⁻⁸ до 100 на импульс.')
 }
}

const header=['shot','added_pg','evaporated_pg','film_pg','mean_height_nm','R','T','A','target_uJ','film_uJ','merged','split','mass_error','R_in','T_in','A_in','target_pg']
const carry=['in_gas_pg','out_gas_pg','in_dust_pg','out_dust_pg','gas_abs_uJ','drag_heat_J','drag_impulse_Ns','backheat_pJ','recycled_pg','recycled_pJ','peak_B_T','isolated_uJ','interference_uJ']
const fmt=x=>Number(x.toPrecision(5))
function tensorMeans(f){
 const mean=get=>{
  let w=0,sum=0
  f.cells.forEach((r,j)=>{
   const value=get(j)
   if(value!=null){w+=r[6];sum+=value*r[6]}
  })
  return w?sum/w:null
 }
 return [...[0,1,2].map(d=>mean(j=>f.tensor_K[j][d])),mean(j=>f.effective[j]>1+1e-9?f.anisotropy[j]:null),mean(j=>f.effective[j]),mean(j=>f.temperature_se_K[j]),mean(j=>f.parallel_Pa?.[j]),mean(j=>f.perpendicular_Pa?.[j]),mean(j=>f.agyrotropy_Q?.[j]),mean(j=>f.Q_bias?.[j])]
}

function lineRows(dist,i){
 const start=dist.line_nodes?dist.line_nodes.slice(0,i).reduce((a,b)=>a+b,0):i*dist.nodes
 return dist.spectrum.slice(start,start+(dist.line_nodes?.[i]??dist.nodes))
}

function photoRows(s){
 return s.records.flatMap(({maxwell:m},i)=>{
  const gas=m?.neutrals,edges=gas?.photo_edges_eV||[]
  return (gas?.photo_hist||[]).flatMap((bins,j)=>bins.map(([count,J],b)=>
    [i+1,j+1,edges[b-1]??0,edges[b]??'∞',count,J]))
 })
}

export function seriesSummary({series:s}){
 if(!s)return ''
 const burst=s.records[0].timeline.length>0
 const rows=s.rows.map((r,i)=>[r[0],fmt(s.records[i].pulse_uJ),...r.slice(1,5).map(fmt),fmt(100*r[15]),fmt(100*r[7])])
 return `<h3>Эволюция покрытия · ${burst?'общая шкала, '+(s.records[0].timeline[0].length-5):rows.length} имп.</h3>
 ${table(['№','мкДж','Приход, пг','Испарилось, пг','Слой, пг','Среднее, нм','A до, %','A после, %'],rows)}
 <p>R, T и A экрана усреднены по пучку. Графики и карты доступны в списках ниже. История мишени и плазмы относится к последнему импульсу.</p>
 ${burst?table(['По отдельности, мкДж','Интерференция, мкДж','На входе, мкДж'],[[
 fmt(s.records[0].isolated_uJ),fmt(s.records[0].interference_uJ),fmt(s.records[0].pulse_uJ)]]):''}
 ${s.global_energy?.terms_J?'<h3>Общий баланс · '+(s.global_energy.strict?'с тепловой обратной связью':'диагностика')+'</h3>'+
 table(['№','Остаток, пДж','Относительно входа','PIC → CR, пДж','PML, пДж','Пакет GPU'],s.records.map((r,i)=>[i+1,fmt(r.global_energy.residual_J*1e12),fmt(r.global_energy.relative),fmt(r.maxwell.cr_transfer_J*1e12),fmt(r.maxwell.pml_J*1e12),r.maxwell.gpu_batch||'—']))+
 table(['№','Газы · рождения ионов по сортам','Ион–атом упругие','Неупругие','CR вверх / вниз с весами','Лимит CR'],s.records.map(({maxwell:m},i)=>[i+1,m.neutral_events.slice(8).join(' / '),m.neutral_events[4],m.neutral_events[5],m.cr_counts.map(fmt).join(' / '),m.neutral_events[7]]))+
 (s.records.some(r=>r.maxwell?.neutrals?.components)?
 table(['№','Газ','Масса, кг','T мин / макс, K','Макс. скорость, м/с'],s.records.flatMap((r,i)=>(r.maxwell?.neutrals?.components||[]).map(c=>{
 const t=c.fields.map(x=>x[4])
 return [i+1,c.gas,fmt(c.mass_kg),fmt(Math.min(...t))+' / '+fmt(Math.max(...t)),fmt(Math.max(...c.fields.map(x=>Math.hypot(x[1],x[2],x[3]))))]
 })))+
 table(['№','Строка CR','Возбуждения PIC','Обратные PIC','Испущено','Поглощено'],s.records.flatMap((r,i)=>(r.maxwell?.neutrals?.events||[]).map((v,j)=>[i+1,j+1,...v.map(x=>fmt(x)),fmt(r.maxwell.neutrals.reabsorbed?.[j]||0)])))+
 table(['№','Поглощено, фДж','Ушло, фДж','PIC → газ, фДж','Отказов ионизации'],s.records.flatMap(({maxwell:m},i)=>{
 const b=m?.neutrals
 return b?.components?[[i+1,fmt(b.absorbed_J*1e15),fmt(b.radiation_J*1e15),fmt(b.exchange_J*1e15),b.starved]]:[]
 }))+
 table(['№','Строка каскада','Заселено атомов'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.cascade_atoms||[]).map((x,j)=>[i+1,j+1,fmt(x)])))+
 table(['Окно','Измеренных интервалов','Внутри 95% до','Внутри 95% после','Реализаций','Нуль, см⁻¹','Наклон, ppm','Шум ρ','Примечание'],s.records.flatMap((r,i)=>{
  const d=r.maxwell?.neutrals?.redistribution?.detector?.comparison
  return d?[[i+1,d.bins,d.covered_before??d.covered,d.covered,d.samples,d.calibration_sigma_cm,d.slope_ppm??0,d.noise_rho??0,
   [d.samples<40?'Малая выборка для оценки хвостов':'',d.calibration_linear_warning?'Калибровочная ошибка велика для линейной поправки':''].filter(Boolean).join('. ')||'—']]:[]
 }))+
 table(['Окно','Сумма измерений','Средняя сумма','95% до','95% после','Внутри после'],s.records.flatMap((r,i)=>{
  const b=r.maxwell?.neutrals?.redistribution?.detector?.comparison?.band
  const interval=(a,z)=>a.toPrecision(5)+'…'+z.toPrecision(5)
  return b?[[i+1,b.observed.toPrecision(5),b.mean.toPrecision(5),interval(b.before_lower,b.before_upper),
   interval(b.lower,b.upper),b.inside?'Да':'Нет']]:[]
 }))+
 table(['№','Линия CR','σ окна, см⁻¹','γ окна, см⁻¹','u центра, см⁻¹'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.redistribution?.widths_cm||[]).map((v,j)=>[i+1,j+1,...v.map(x=>x.toPrecision(5)),m.neutrals.redistribution.centroid_sigma_cm?.[j]?.toPrecision(5)??'—'])))+
 table(['№','Линия','Узлов в конце','Смен сетки частот','Шагов с нехваткой узлов'],s.records.flatMap(({maxwell:m},i)=>{
  const r=m?.neutrals?.redistribution
  return (r?.line_nodes||[]).map((count,j)=>[i+1,j+1,count,r.line_node_changes[j],r.line_limit_steps[j]])
 }))+
 table(['№','Шаг','Txx, К','Tyy, К','Tzz, К','Анизотропия','Nэфф ср.','SE(T) ср., К','P∥ ср., Па','P⊥ ср., Па','Негиротропия Q','Фон Q при Nэфф ≥ 10'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.electrons?.frames||[]).filter(f=>f.tensor_K).map(f=>{
  const v=tensorMeans(f)
  return [i+1,f.step,...v.map(x=>x==null?'—':x.toPrecision(5))]
 })))+
 (s.records.find(r=>r.maxwell?.neutrals?.transition_intervals?.length)?.maxwell.neutrals.transition_intervals
  ?table(['Газ','Переход','Уровни, см⁻¹','Энергия, эВ','Граница ошибки, эВ','Мин., эВ','Макс., эВ','Интервалы уровней','u(E), эВ'],
   s.records.find(r=>r.maxwell?.neutrals?.transition_intervals?.length).maxwell.neutrals.transition_intervals.map(d=>
    [d.gas,d.line,d.lower_cm1+' → '+d.upper_cm1,...[d.energy_eV,d.error_bound_eV,d.min_eV,d.max_eV].map(x=>x.toPrecision(6)),d.unresolved?'перекрываются':'разделены',d.sigma_eV?.toPrecision(5)??'—'])):'')+
 (s.records.some(r=>r.maxwell?.partial_dcs?.length)?table(['E, эВ','Мин. угол, °','Макс. угол, °','Узлы','Частичное σ, м²','Частичное σmt, м²'],
  s.records.find(r=>r.maxwell?.partial_dcs?.length).maxwell.partial_dcs.map(([e,a,b,n,x,y])=>[e,a,b,n,x.toExponential(5),y.toExponential(5)])):'')+
 (s.records.some(r=>r.maxwell?.dcs_experiment)?'<p>NF₃ · упругое рассеяние 20–130°. Погрешность измерений ДС 15%. RMS по пяти исключённым углам. Изменения интегралов относительно шага 10°.</p>'+
  table(['Энергия, эВ','Шаг, °','σ, м²','σmt, м²','Δσ, %','Δσmt, %','RMS, %'],
   s.records.find(r=>r.maxwell?.dcs_experiment).maxwell.dcs_experiment.rows.flatMap(d=>d.partial_m2.map(([a,b],k)=>
    [d.energy_eV,[40,20,10][k],a.toExponential(4),b.toExponential(4),...(k===2?['—','—','—']:[...d.relative_to_fine[k],d.held_out_rms[k]].map(x=>fmt(100*x)))]))):'')+
 (s.records.some(r=>r.maxwell?.dcs_report?.length)?table(
  ['Окно','Газ','Канал ДС','Переход','Режим','Проверено','Без эталона','Выше допуска','E макс. ошибки, эВ','∫ ДС, м²','Эталон, м²','Расхождение, %'],
  s.records.flatMap((r,i)=>(r.maxwell?.dcs_report||[]).map(d=>[i+1,d.gas,d.channel,d.line||'все',d.discrete===false?'только сверка':'MCC',d.checked,d.missing,d.mismatch,
   d.energy_eV??'—',d.integral_m2?.toExponential(4)??'—',d.reference_m2?.toExponential(4)??'—',d.relative==null?'—':fmt(100*d.relative)]))):'')+
 (s.records.some(r=>r.maxwell?.dcs_report?.length)?table(
  ['Окно','Газ','Канал','Переход','E, эВ','σmt, м²','Эталон, м²','Сверено','Вне таблицы','Выше допуска','Ошибка σmt, %','Δ сетки σ, %','Δ сетки σmt, %','Порядок σ','Порядок σmt','Углы до / после','Уровни, см⁻¹','σ∥ при E, м²','Макс. ошибка CDF, %','E ошибки CDF, эВ','Выше 0,1%','Выборка'],
  s.records.flatMap((r,i)=>(r.maxwell?.dcs_report||[]).map(d=>[i+1,d.gas,d.channel,d.line||'все',d.mt_energy_eV,
   d.mt_m2?.toExponential(4),d.mt_reference_m2?.toExponential(4)??'—',d.mt_checked,d.mt_missing,d.mt_mismatch,
   ...[d.mt_relative,d.angular_change,d.angular_mt_change].map(x=>x==null?'—':fmt(100*x)),
   d.angular_order?.toFixed(2)??'—',d.angular_mt_order?.toFixed(2)??'—',
   d.angular_nodes?d.input_nodes+' / '+d.angular_nodes:'—',d.levels_cm1?.join(' → ')??'—',
   d.longitudinal_m2?.find(([E])=>E===d.mt_energy_eV)?.[1]?.toExponential(4)??'—',
   d.cdf_error==null?'—':fmt(100*d.cdf_error),d.cdf_energy_eV??'—',d.cdf_above??'—',d.exact_sampling?'линейная ДС':'по интервалам']))):'')+
 (s.records.some(r=>r.maxwell?.neutrals?.eedf_cr&&r.maxwell.neutrals.cr_retry_causes)?table(
  ['Окно','Дроблений CR','Лимит расхода','Населённости','Энергия смеси','Энергия по газам'],
  s.records.map(({maxwell:m},i)=>{
   const c=m?.neutrals?.cr_retry_causes
   return [i+1,m?.neutrals?.cr_retries??0,c?.reservoir??0,c?.population??0,c?.energy??0,
    c?.gas_energy?.map((x,g)=>'№'+(g+1)+' · '+x).join(' / ')||'—']
  }))+'<small>Одна отклонённая проба может иметь несколько причин. Номера газов соответствуют порядку смеси.</small>':'')+
 (s.records.some(r=>r.maxwell?.neutrals?.eedf_cr)?table(
  ['Окно','Ошибка энергии CR / запас','Макс. доля допуска по смеси и газам','Выше допуска на 1/32','Переносов уровней AMR','Повторных использований GPU'],
  s.records.map(({maxwell:m},i)=>[i+1,m.neutrals?.cr_energy_error?.toExponential(4)??'—',m.neutrals?.cr_energy_usage?.toPrecision(5)??'—',m.neutrals?.cr_energy_floor??0,
   m.neutrals?.cr_amr_transfers??0,m.neutrals?.cr_amr_reuse??0])):'')+
 (s.records.some(r=>r.maxwell?.neutrals?.eedf_cr)?table(['Окно','ФРЭЭ → CR','Повторов','Мин. Δt / Δt газа','Превышений на мин. шаге','Ограничений энергии','Матриц GPU','Взвешенная ошибка CR','Выше допуска','Дрейф газа, Дж','Пересчётов ФРЭЭ','Ячеек в очередях GPU','Возвратов населённостей с GPU','Отдача по газам, Дж'],s.records.map((r,i)=>{
  const n=r.maxwell?.neutrals
  return [i+1,n?.eedf_cr?'вкл.':'выкл.',n?.cr_retries??0,n?.cr_min_fraction??1,n?.cr_floor??0,n?.cr_limited??0,n?.cr_gpu_systems??0,n?.cr_error?.toExponential(3)??'—',n?.cr_error_floor??0,n?.cr_drift_J?.toExponential(3)??'—',n?.cr_mid_trials??0,n?.cr_queued??0,n?.cr_population_syncs??0,n?.components?.map(c=>c.cr_recoil_J?.toExponential(3)).join(' / ')||'—']
 })):'')+
 table(['№','Последний шаг','Канал','Событий/с по объёму'],s.records.flatMap(({maxwell:m},i)=>{
  const f=m?.neutrals?.electrons?.frames?.at(-1)
  return (f?.rates||[]).map(r=>[i+1,f.step,r.channel,r.events_s.toExponential(5)])
 }))+
 table(['№','Линия','Макс. N·We/C','Ячеек × шагов вне изоляции'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.redistribution?.isolation||[]).map(r=>[i+1,r.line,r.max_ratio.toPrecision(5),r.violations])))+
 table(['№','Шаг','Время, пс','Tₑ средняя, К','Электронов','Энергия, фДж'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.electrons?.frames||[]).map(f=>{
  const w=f.cells.reduce((a,r)=>a+r[6],0)
  return [i+1,f.step,fmt(f.time_s*1e12),w?fmt(f.cells.reduce((a,r)=>a+r[6]*r[10],0)/w):'—',fmt(w),f.bins.length?fmt(f.bins.reduce((a,r)=>a+r[1],0)*1e15):'—']
 })))+
 table(['№','Линия','Расширений окна','Tₑ min, К','Tₑ max, К','Шаги за пределами STARK-B'],s.records.flatMap(({maxwell:m},i)=>{
  const r=m?.neutrals?.redistribution
  return r?.expansions?.length||r?.stark_clamped?.length?r.widths_cm.map((_,j)=>[i+1,j+1,r.expansions?.[j]??0,...(r.electron_K.length?r.electron_K.map(x=>x.toPrecision(5)):['—','—']),r.stark_clamped?.[j]??0]):[]
 }))+
 table(['№','Газ','От, эВ','До, эВ','Фотоэлектроны','Энергия, фДж'],photoRows(s).filter(r=>r[4]>0).map(r=>[...r.slice(0,4),fmt(r[4]),fmt(r[5]*1e15)]))+
 table(['№','Линия','σ min','σ max','γ min','γ max','Ударное max','Штарк max · см⁻¹'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.redistribution?.local_widths_cm||[]).map((v,j)=>[i+1,j+1,...v.map(x=>x.toPrecision(5))])))+
 table(['№','Каскад','Газ','Фотоионизации','Поглощено, фДж'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.photo_counts||[]).flatMap((row,j)=>row.flatMap((x,g)=>x>0?[[i+1,j+1,g+1,fmt(x),fmt(m.neutrals.photo_energy_J[j][g]*1e15)]]:[]))))+
 table(['№','Газ','Кинетическая энергия фотопар, фДж'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.photo_excess_J||[]).flatMap((x,j)=>x>0?[[i+1,j+1,fmt(x*1e15)]]:[])))+
 table(['№','Шаги с памятью','Переносы памяти AMR','Фотоны +X','−X','+Y','−Y','+Z','−Z'],s.records.flatMap(({maxwell:m},i)=>{
  const r=m?.neutrals?.redistribution
  return r?.directional_escape?.length?[[i+1,r.memory_steps??0,r.memory_remaps,...r.directional_escape.map(x=>fmt(x))]]:[]
 }))+
 table(['№','Каскад','Газ','Нагрев континуумом, фДж'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.continuum_heat_J||[]).flatMap((row,j)=>row.map((x,g)=>[i+1,j+1,g+1,fmt(x*1e15)]))))+
 table(['№','Энергия связи, фДж','Континуум на выходе, фДж'],s.records.flatMap(({maxwell:m},i)=>m?.neutrals?.cascade_atoms?.length?[[i+1,fmt(m.neutrals.capture_binding_J*1e15),fmt(m.neutrals.free_bound_J*1e15)]]:[]))+
 table(['№','Строка CR','Фотоны с памятью частоты'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.redistribution?.coherent_photons||[]).map((x,j)=>[i+1,j+1,x.toExponential(4)])))+
 table(['№','Линия источника','Линия поглощения','Фотонов'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.redistribution?.transfer||[]).flatMap((row,j)=>row.flatMap((x,k)=>x>0?[[i+1,j+1,k+1,x.toExponential(4)]]:[]))))+
 table(['№','Строка CR','Тепло перераспределения, Дж'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.redistribution?.heat_J||[]).map((x,j)=>[i+1,j+1,x.toExponential(4)])))+
 table(['№','Газ','Ионизовано','Вернулось','Δ атомов','Δpₓ, Н·с','Δpᵧ, Н·с','ΔpZ, Н·с'],s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.impulse_Ns||[]).map((v,j)=>[i+1,j+1,fmt(m.neutrals.ionized[j]),fmt(m.neutrals.returned?.[j]||0),fmt((m.neutrals.returned?.[j]||0)-m.neutrals.ionized[j]),...v.map(x=>x.toExponential(4))]))):'')+
 '<small>Результаты по статьям в Дж сохранены в JSON, раздел global_energy. В режиме диагностики работа сил в расплаве не вычитается из тепла.</small>':''}
 ${s.records[0].maxwell?'<h3>Максвелл · поля факела</h3>'+table(['№','Энергия поля и тока, пДж','Нагрев, пДж','Невязка','Макс. шаг, рад'],
 s.records.map(({maxwell:m},i)=>[i+1,fmt(m.final_J*1e12),fmt(m.heat_J*1e12),fmt(m.error),fmt(m.phase_step)]))+
 (s.records[0].maxwell.cells?table(['№','Листья','Шаги','Убыль при переносе, пДж','Электроны PIC','Кинетическая энергия, пДж','Пересечения','Невязка заряда'],
 s.records.map(({maxwell:m},i)=>[i+1,m.cells.length,m.steps,fmt(m.wave_loss_J*1e12),m.pic_count,fmt(m.kinetic_J*1e12),m.crossings,fmt(m.continuity)])):'')+
 (s.records.some(r=>r.maxwell.ion_count||r.maxwell.pic_count||r.maxwell.pic_gpu)?'<h3>Кинетика PIC · '+(s.records.some(r=>r.maxwell.pic_gpu)?'OpenCL':'CPU')+'</h3>'+
 table(['№','Ионы','Энергия ионов, пДж','Рассеяние','Перезарядка','Ионизация','Рекомбинация','Пропущено рождений'],
 s.records.map(({maxwell:m},i)=>[i+1,m.ion_count,fmt(m.ion_J*1e12),...m.events]))+
 table(['№','Z = 1','Z = 2','Z = 3','Z = 4','Рост Z','Захват из другой пары','Возбуждение'],
 s.records.map(({maxwell:m},i)=>[i+1,...m.charge_states,m.pair_events[4],m.pair_events[5],m.pair_events[7]]))+
 table(['№','e–e','i–i','e–i','Вне малых углов','Газ, пДж','Мишень, пДж','Без приёмника, пДж'],
 s.records.map(({maxwell:m},i)=>[i+1,...m.pair_events.slice(0,4),fmt(m.heat_J*1e12),fmt(m.pic_target_J*1e12),fmt(m.pic_unused_J*1e12)]))+
 (s.records.some(r=>r.maxwell.species?.length)?
 table(['№','Сорт','Ионов с учётом веса','Заряд в e'],s.records.flatMap(({maxwell:m},i)=>(m.species||[]).map(([name,n,q])=>[i+1,esc(name),fmt(n),fmt(q)])))+
 table(['№','Девозбуждения','Блокировки','Вторичные, пДж','Ионизация, пДж','Вылет, пДж'],
 s.records.map(({maxwell:{balance:b}},i)=>[i+1,b?.superelastic||0,b?.blocked||0,...['secondary_J','ionization_J','escape_J'].map(k=>fmt((b?.[k]||0)*1e12))]))+
 table(['№','Ток','Дефект обмена, пДж','Проекция, пДж','Макс. поправка, %','Дисбаланс, пДж','Отн. остаток учёта'],
 s.records.map(({maxwell:m},i)=>[i+1,m.face_ampere?'Грани':'Объём',fmt((m.balance?.exchange_J||0)*1e12),fmt((m.balance?.projected_J||0)*1e12),fmt((m.balance?.max_projection||0)*100),fmt((m.balance?.physical_J||0)*1e12),fmt(m.balance?.relative||0)]))+
 '<small>Дисбаланс включает влияние численной схемы. Остаток учёта исключает измеренные поправки. Для закона Ампера на гранях показана одна невязка Гаусса в обеих колонках. Полная разбивка энергии в JSON.</small>':'')+
 table(['№','Гаусс до, Кл/м³','После, Кл/м³','Поправка энергии, пДж'],
 s.records.map(({maxwell:m},i)=>[i+1,fmt(m.gauss_before),fmt(m.gauss_after),fmt(m.correction_J*1e12)])):'')+
 '<button id="ap-fields-export" type="button">Поля 3D CSV</button>':''}
 <h3>Факел и взвесь</h3>
 ${table(['№','Газ до, пг','Газ после, пг','Взвесь до, пг','Взвесь после, пг','Поглощено газом, мкДж','Нагрев трением, пДж'],
 s.records.map((r,i)=>[i+1,...carry.slice(0,5).map(k=>fmt(r[k])),fmt(r.drag_heat_J*1e12)]))}
 <p>${burst?'На общей шкале время относится к концу интервала, мощность усреднена по интервалу.':'Значения «после» учитывают паузу до следующего импульса. После последнего импульса паузы нет.'}</p>
 ${table(['№','Возврат излучения, пДж','Пар слоя, пг','Нагрев газа паром, пДж','Пик своего B, Тл'],
 s.records.map((r,i)=>[i+1,...carry.slice(7,11).map(k=>fmt(r[k]))]))}
 <button id="ap-series-export" type="button">Вся серия CSV</button>
 ${s.records.some(r=>r.maxwell?.neutrals?.electrons?.frames?.[0]?.tensor_K)?'<button id="ap-tensor-export" type="button">Тензор и давление CSV</button> <label><input id="ap-group-base" type="checkbox"> Общая базовая сетка AMR</label> <button id="ap-group-select" type="button">Сравнить запуски CSV</button><input id="ap-group" type="file" multiple hidden accept=".csv"><span id="ap-group-info" role="status"> Выберите CSV тензора с разными seed электронов и PIC-MCC.</span>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.electrons?.frames?.[0]?.rates)?'<button id="ap-rate-export" type="button">Реакции ФРЭЭ CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.electrons?.frames)?'<button id="ap-eedf-export" type="button">Электроны AMR CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.photo_hist?.length)?'<button id="ap-photo-export" type="button">Фотоэлектроны CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.redistribution?.spectrum)?'<button id="ap-spectrum-export" type="button">Спектр газа CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.redistribution?.detector?.comparison?.band)?'<button id="ap-measured-cov-export" type="button">Ковариации сверки CSV</button><button id="ap-measured-band-export" type="button">Суммы интервалов CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.redistribution?.detector?.comparison)?'<button id="ap-measured-export" type="button">Сверка с измерениями CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.redistribution?.detector)?'<button id="ap-detector-export" type="button">Ковариации спектрометра CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.transition_covariance?.lines.length)?'<button id="ap-cov-export" type="button">Ковариации переходов CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.leaf_trials)?'<button id="ap-leaf-export" type="button">Карта листьев CR · 3D CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.cr_retry_map)?'<button id="ap-cr-map-export" type="button">Дробление CR · 3D CSV</button>':''}
 ${s.records.some(r=>r.maxwell?.neutrals?.components)?'<button id="ap-gas-export" type="button">Нейтральные газы 3D CSV</button>':''}
 <button id="ap-path-export"  type="button">Траектории CSV</button>
 <p>Максимум поля взвеси в последнем расчёте ${fmt(s.records.at(-1).peak_field)} В/м. Столкновений пробных частиц ${s.records.at(-1).hits}.</p>`
}

export function seriesPlots({series:s,cloud:n,wave3d:w}){
 const list=[]
 if(s){
  const trace=s.records[0].timeline
  if(trace.length){
   const pulses=Array.from({length:trace[0].length-5},(_,i)=>'P'+(i+1))
   const cols=['end_ns','total_W','target_uJ','gas_pg','layer_pg',...pulses.map(p=>p+'_W')]
   list.push(['Перекрытие · мощность','нс',['На входе, Вт',...pulses],'burst',cols,trace,[0,1,...pulses.map((_,i)=>5+i)]],
    ['Общая шкала · поглощение мишени','нс',['мкДж'],'burst-dose',cols,trace,[0,2]],
    ['Общая шкала · массы','нс',['Газ, пг','Слой, пг'],'burst-mass',cols,trace,[0,3,4]])
  }else list.push(['Серия · масса покрытия','имп.',['Приход, пг','Удалено, пг','Осталось, пг'],'film',header,s.rows,[0,1,2,3]],
   ['Серия · оптика на длине волны лазера','имп.',['R','T','A'],'feedback',header,s.rows,[0,5,6,7]],
   ['Серия · поглощение до и после','имп.',['A до','A после'],'absorption',header,s.rows,[0,15,7]])
  s.spectra.forEach((spec,i)=>list.push([trace.length?'Экран после серии':'Экран после импульса '+(i+1),'нм',['R','T','A'],'film-'+(i+1),['lambda_nm','R','T','A'],spec]))
  s.records.forEach((pop,j)=>{
  if(pop.maxwell){
   const electrons=pop.maxwell.neutrals?.electrons
   if(electrons?.frames?.length){
    const frames=electrons.frames
    const dz=frames.reduce((max,f)=>f.cells.reduce((v,r)=>Math.max(v,r[5]),max),0)
    const layers=new Map()
    frames.forEach((f,t)=>f.cells.forEach(r=>{
     const z=Math.floor(r[2]/dz)
     if(!layers.has(z))layers.set(z,frames.map(()=>[0,0]))
     const pair=layers.get(z)[t]
     pair[0]+=r[6]*r[10]
     pair[1]+=r[6]
    }))
    const rows=[...layers].sort((a,b)=>a[0]-b[0]).filter(([,v])=>v.every(p=>p[1]>0))
      .map(([z,v])=>[(z+.5)*dz*1e6,...v.map(([sum,w])=>sum/w)])
    if(rows.length>1)list.push(['Температура электронов · окно '+(j+1),'z, мкм',frames.map(f=>'К · шаг '+f.step),
     'electron-temperature-'+(j+1),['z_um',...frames.map(f=>'Te_K_step_'+f.step)],rows,[0,...frames.map((_,b)=>b+1)]])
   }
   if(electrons?.edges_eV?.length&&electrons.frames.length>1){
    const labels=[0,...electrons.edges_eV].map((x,b)=>x+'–'+(electrons.edges_eV[b]??'∞')+' эВ')
    list.push(['Электроны PIC · окно '+(j+1),'пс',labels,'eedf-'+(j+1),['time_ps',...labels],
      electrons.frames.map(f=>[f.time_s*1e12,...f.bins.map(r=>r[0])]),labels.map((_,b)=>b).concat(labels.length)])
   }
   if(electrons?.frames?.[0]?.tensor_K&&electrons.frames.length>1){
    const ts=electrons.frames.map(f=>[f.time_s*1e12,...tensorMeans(f).slice(0,3)])
    const gyro=electrons.frames.map(f=>[f.time_s*1e12,tensorMeans(f)[8]]).filter(r=>r[1]!=null)
    if(gyro.length>1)list.push(['Негиротропия Q · окно '+(j+1),'пс',['Q'],'agyrotropy-'+(j+1),['time_ps','Q'],gyro,[0,1]])
    const pressures=electrons.frames.map(f=>[f.time_s*1e12,...tensorMeans(f).slice(6,8)])
    if(pressures.every(r=>r[1]!=null))list.push(['Давление электронов · окно '+(j+1),'пс',['P∥, Па','P⊥, Па'],'pressure-'+(j+1),['time_ps','P_parallel_Pa','P_perp_Pa'],pressures,[0,1,2]])
    if(ts.every(r=>r[1]!=null))list.push(['Тензор Tₑ · окно '+(j+1),'пс',['Txx, К','Tyy, К','Tzz, К'],'tensor-'+(j+1),['time_ps','Txx_K','Tyy_K','Tzz_K'],ts,[0,1,2,3]])
   }
   if(electrons?.frames?.[0]?.rates&&electrons.frames.length>1){
    electrons.frames[0].rates.forEach((r,c)=>{
     list.push(['ФРЭЭ · '+r.channel+' · окно '+(j+1),'пс',['Событий/с'],'reaction-'+(j+1)+'-'+c,['time_ps','events_s'],
      electrons.frames.map(f=>[f.time_s*1e12,f.rates[c].events_s]),[0,1]])
    })
   }
   const dist=pop.maxwell.neutrals?.redistribution
   if(dist?.detector){
    const d=dist.detector
    const rows=d.photons.map((n,k)=>[(d.edges_cm[k]+d.edges_cm[k+1])/2,n,d.uncertainty_photons[k]])
    list.push(['Спектрометр · окно '+(j+1),'см⁻¹',['Фотонов на интервал','Стандартная неопределённость'],
      'detector-'+(j+1),['wavenumber_cm_inverse','photons','standard_uncertainty_photons'],rows,[0,1,2]])
   }
   if(dist?.detector?.ensemble){
    const d=dist.detector,e=d.ensemble
    const centre=k=>(d.edges_cm[k]+d.edges_cm[k+1])/2
    list.push(['Средний спектр · окно '+(j+1),'см⁻¹',['Номинал','Среднее ансамбля','Ошибка среднего'],
     'ensemble-mean-'+(j+1),['wavenumber_cm_inverse','nominal_photons','mean_photons','mean_standard_error'],
     d.photons.map((n,k)=>[centre(k),n,e.mean_photons[k],e.mean_error_photons[k]]),[0,1,2,3]])
    list.push(['Неопределённость спектра · окно '+(j+1),'см⁻¹',['Линейная','Ансамбль'],
     'ensemble-sigma-'+(j+1),['wavenumber_cm_inverse','linear_sigma_photons','ensemble_sigma_photons'],
     d.photons.map((_,k)=>[centre(k),d.uncertainty_photons[k],e.uncertainty_photons[k]]),[0,1,2]])
   }
   if(dist?.detector?.comparison){
    const rows=dist.detector.comparison.rows.map(r=>[(r.lo_cm+r.hi_cm)/2,r.observed,r.mean,r.lower,r.upper])
    list.push(['Сверка спектра · окно '+(j+1),'см⁻¹',['Измерение','Среднее ансамбля','Граница 2,5%','Граница 97,5%'],
      'measured-'+(j+1),['wavenumber_cm_inverse','measured_photons','ensemble_mean','lower_95','upper_95'],rows,[0,1,2,3,4]])
   }
   if(dist?.detector?.comparison?.band){
    const rows=dist.detector.comparison.rows.map(r=>[(r.lo_cm+r.hi_cm)/2,r.upper-r.lower,r.before_upper-r.before_lower])
    list.push(['Ширина интервалов до и после · окно '+(j+1),'см⁻¹',['После','До'],
      'comparison-width-'+(j+1),['wavenumber_cm_inverse','width_after','width_before'],rows,[0,1,2]])
   }
   if(dist?.nodes)for(let i=0;i<dist.transfer.length;i++){
    const rows=lineRows(dist,i)
    list.push(['Выход фотонов · окно '+(j+1)+' · линия '+(i+1),'см⁻¹',['Фотонов на узел'],
      'photons-'+(j+1)+'-'+(i+1),['wavenumber_cm_inverse','escaped_photons'],rows,[0,1]])
   }
   for(const component of pop.maxwell.neutrals?.components||[]){
    const planes=new Map()
    const width=pop.maxwell.cells.reduce((max,c)=>Math.max(max,c[5]),0)
    pop.maxwell.cells.forEach(([,,z,dx,dy,dz],i)=>{
     const [n,,,vz,T,P]=component.fields[i]
     const bin=Math.floor(z/width),V=dx*dy*dz
     const a=planes.get(bin)||[0,0,0,0,0,0]
     a[0]+=V
     a[1]+=n*V
     a[2]+=n*T*V
     a[3]+=n*vz*V
     a[4]+=z*V
     a[5]+=P*V
     planes.set(bin,a)
    })
    const rows=Array.from(planes.values(),([V,N,T,v,z,P])=>[z/V*1e6,N/V,T/N,v/N,P/V]).sort((a,b)=>a[0]-b[0])
    for(const [col,name,unit] of [[1,'концентрация','м⁻³'],[2,'температура','К'],[3,'скорость Z','м/с'],[4,'давление','Па']])
     list.push(['Газ '+component.gas+' · '+name+' · '+(j+1),'мкм',[unit],'gas-'+component.gas+'-'+j+'-'+col,['z_um','n_m3','T_K','vz_ms','P_Pa'],rows,[0,col]])
   }
   const cols=['time_ns','E_V_m','B_T','J_A_m2','energy_pJ','heat_pJ','work_pJ']
   for(const [id,name,labels,idx] of [['electric','Электрическое поле',['В/м'],[0,1]],['induction','Магнитная индукция',['Тл'],[0,2]],['current','Электронный ток',['А/м²'],[0,3]],['emenergy','Энергия',['Поле и ток, пДж','Тепло, пДж','Работа источника, пДж'],[0,4,5,6]]])
    list.push(['Максвелл · '+name+' · '+(j+1),'нс',labels,id+'-'+(j+1),cols,pop.maxwell.history,idx])
  }
  if(pop.velocity_m_s.length)list.push(['Скорости фракций · '+(j+1),'№',['vx','vy','vz'],'speeds-'+(j+1),
   ['bin','vx_m_s','vy_m_s','vz_m_s'],pop.velocity_m_s.map((v,i)=>[i+1,...v])])
  if(pop.gap.length>1){
   const cols=['time_ns','gas_pg','suspended_pg','deposit_pg','peak_ne_m3','peak_Te_K']
   list.push(['Пауза после импульса '+(j+1)+' · массы','нс',['Газ, пг','Взвесь, пг','Осадок, пг'],'gap-'+(j+1),cols,pop.gap,[0,1,2,3]],
    ['Пауза после импульса '+(j+1)+' · электроны','нс',['Пиковая температура, К'],'gap-Te-'+(j+1),cols,pop.gap,[0,5]])
  }
  const fractions=pop.sizes.map(([mass,count,q],i)=>[i+1,mass*1e15,count,q])
  list.push(['Взвесь · масса по фракциям · импульс '+(j+1),'№',['пг'],'sections-'+(j+1),['bin','mass_pg','count','charge_C'],fractions,[0,1]])
  })
  if(s.paths.length){
   const paths=s.paths.map(([t,xyz])=>[t,...xyz.slice(0,3).map(p=>p[2])])
   const labels=paths[0].slice(1).map((_,i)=>'z'+(i+1)+', мкм')
   list.push(['Пробные частицы · импульс '+s.track_shot,'нс',labels,'height',['time_ns',...labels],paths])
  }
 }
 if(w?.transverse)list.push(['3D · поперечная скорость поверхности','нс',['м/с'],'shear',['time_ns','speed_m_s'],w.transverse])
 return list
}

export function seriesMaps({series:s,cloud:n}){
 const sets=[]
 if(!s)return sets
 const size=Math.sqrt(s.maps[0].length)
 s.maps.forEach((map,i)=>{
  const rows=map.map((v,j)=>[j%size,Math.floor(j/size),...v])
  for(const [col,name,unit] of [[2,'толщина','нм'],[5,'поглощение','доля']]){
   sets.push([(s.records[i].timeline.length?'Серия':'Импульс '+(i+1))+' · '+name,unit,rows,col,['ix','iy','thickness_nm','R','T','A'],n.step_um])
  }
 })
 if($('ap-measured-cov-export'))$('ap-measured-cov-export').onclick=()=>csv('measured-predictive-covariance',
  ['window','bin_i','bin_j','before_photons2','after_photons2'],
  s.records.flatMap((r,w)=>{
   const d=r.maxwell?.neutrals?.redistribution?.detector?.comparison
   return d?.band?d.covariance_photons2.flatMap((row,i)=>row.map((v,j)=>
    [w+1,d.rows[i].bin,d.rows[j].bin,d.covariance_before_photons2[i][j],v])):[]
  }))
 if($('ap-measured-band-export'))$('ap-measured-band-export').onclick=()=>csv('measured-band',
  ['window','observed_photons','ensemble_mean','before_lower_95','before_upper_95','after_lower_95','after_upper_95','inside_before','inside_after'],
  s.records.flatMap((r,w)=>{
   const b=r.maxwell?.neutrals?.redistribution?.detector?.comparison?.band
   return b?[[w+1,b.observed,b.mean,b.before_lower,b.before_upper,b.lower,b.upper,Number(b.inside_before),Number(b.inside)]]:[]
  }))
 if($('ap-measured-export'))$('ap-measured-export').onclick=()=>csv('measured-spectrum-comparison',
  ['window','bin','lo_cm','hi_cm','observed_photons','measurement_sigma','ensemble_mean','ensemble_lower_95','ensemble_upper_95','predictive_lower_95','predictive_upper_95','inside','before_lower_95','before_upper_95','inside_before'],
  s.records.flatMap((r,i)=>(r.maxwell?.neutrals?.redistribution?.detector?.comparison?.rows||[])
   .map(d=>[i+1,d.bin,d.lo_cm,d.hi_cm,d.observed,d.measurement_sigma,d.mean,d.raw_lo,d.raw_hi,d.lower,d.upper,Number(d.inside),d.before_lower??d.lower,d.before_upper??d.upper,Number(d.inside_before??d.inside)])))
 if($('ap-detector-export'))$('ap-detector-export').onclick=()=>csv('detector-covariance',
  ['window','bin_i','bin_j','i_lo_cm','i_hi_cm','j_lo_cm','j_hi_cm','covariance_photons2','ensemble_covariance_photons2'],
  s.records.flatMap((r,i)=>{
   const d=r.maxwell?.neutrals?.redistribution?.detector
   return d?d.covariance_photons2.flatMap((row,j)=>row.map((v,k)=>
    [i+1,j+1,k+1,d.edges_cm[j],d.edges_cm[j+1],d.edges_cm[k],d.edges_cm[k+1],v,d.ensemble?.covariance_photons2[j][k]??''])):[]
  }))
 if($('ap-cov-export'))$('ap-cov-export').onclick=()=>{
  const covariance=s.records.find(r=>r.maxwell?.neutrals?.transition_covariance?.lines.length).maxwell.neutrals.transition_covariance
  csv('transition-covariance',['line',...covariance.lines.map(n=>'line_'+n+'_eV2')],
   covariance.matrix_eV2.map((row,i)=>[covariance.lines[i],...row]))
 }
 s.records.forEach((r,i)=>{
  const leaves=r.maxwell?.neutrals?.leaf_trials
  if(!leaves?.length)return
  const side=leaves.reduce((end,[x,y,z,w])=>Math.max(end,x+w),0)
  const rows=Array.from({length:side*side},(_,j)=>[j%side,Math.floor(j/side),0,0,0])
  for(const [x,y,z,w,rejected,attempts] of leaves){
   for(let dy=0;dy<w;dy++)for(let dx=0;dx<w;dx++){
    const row=rows[(y+dy)*side+x+dx]
    row[2]+=rejected/(w*w)
    row[3]+=attempts/(w*w)
   }
  }
  for(const row of rows)row[4]=row[3]?row[2]/row[3]:0
  sets.push(['Окно '+(i+1)+' · доля отклонений CR по Z','доля',rows,4,['ix','iy','rejected_area','attempts_area','fraction'],r.maxwell.neutrals.leaf_pitch_m*1e6])
 })
 if($('ap-leaf-export'))$('ap-leaf-export').onclick=()=>csv('leaf-rates',['window','ix','iy','iz','width','rejected','attempts','fraction'],
  s.records.flatMap((r,i)=>(r.maxwell?.neutrals?.leaf_trials||[]).map(row=>[i+1,...row,row[5]?row[4]/row[5]:''])))
 const crMaps=s.records.map(r=>r.maxwell?.neutrals?.cr_retry_map)
 crMaps.forEach((m,i)=>{
  if(!m)return
  const [,ny,nx]=m.shape_zyx
  const rows=Array.from({length:nx*ny},(_,j)=>[j%nx,Math.floor(j/nx),...m.columns.map(()=>0)])
  m.counts.forEach((v,j)=>v.forEach((x,k)=>rows[j%rows.length][k+2]+=x))
  const labels=['все повторы','запас энергии','населённости','ошибка энергии']
  m.columns.forEach((name,k)=>sets.push(['Окно '+(i+1)+' · CR · сумма по Z · '+(labels[k]||'газ '+(k-3)),
   'повторов',rows,k+2,['ix','iy',...m.columns],m.spacing_m[0]*1e6]))
 })
 if($('ap-cr-map-export'))$('ap-cr-map-export').onclick=()=>csv('cr-retries-3d',
  ['window','ix','iy','iz','dx_m','dy_m','dz_m',...crMaps.find(Boolean).columns],
  crMaps.flatMap((m,i)=>{
   if(!m)return []
   const [,ny,nx]=m.shape_zyx
   return m.counts.map((v,j)=>[i+1,j%nx,Math.floor(j/nx)%ny,Math.floor(j/(nx*ny)),...m.spacing_m,...v])
  }))
 $('ap-series-export').onclick=()=>csv('series',[...header,'pulse_uJ','peak_field_V_m','contacts','energy_error','FDTD_R','FDTD_T','FDTD_A',...carry],
   s.rows.map((r,i)=>[...r,s.records[i].pulse_uJ,s.records[i].peak_field,s.records[i].hits,s.records[i].energy_error,
     ...['R','T','A'].map(k=>s.fdtd[i]?.[k]??''),...carry.map(k=>s.records[i][k])]))
 const keys=['window','step','time_s','x_m','y_m','z_m','dx_m','dy_m','dz_m']
 const byFrame=fn=>s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.electrons?.frames||[]).flatMap(f=>
  f.cells.flatMap((row,j)=>fn(f,j,[i+1,f.step,f.time_s,...row.slice(0,6)]))))
 if($('ap-group-select')){
  const picker=$('ap-group'),status=$('ap-group-info')
  $('ap-group-select').onclick=()=>picker.click()
  picker.onchange=async()=>{
   try{
    const files=[...picker.files],batch=ensemble($('ap-group-base').checked)
    if(files.reduce((a,f)=>a+f.size,0)>64*1024*1024)throw Error('Для сравнения выберите до 64 МиБ CSV.')
    for(const f of files)batch.add(await f.text())
    const {header,rows}=batch.result()
    csv('electron-ensemble',header,rows)
    status.textContent=' Запусков '+files.length+' · общих строк '+rows.length
   }catch(e){status.textContent=e.message}
   finally{picker.value=''}
  }
 }
 if($('ap-tensor-export'))$('ap-tensor-export').onclick=()=>csv('temperature-tensor',
  [...keys,'Txx_K','Tyy_K','Tzz_K','Txy_K','Txz_K','Tyz_K','Tmin_K','Tmid_K','Tmax_K','anisotropy','N_eff','SE_T_K','Bx_T','By_T','Bz_T','P_parallel_Pa','P_perp_Pa','pic_seed','pic_initial_seed','agyrotropy_Q','electron_weight','base_dx_m','base_dy_m','base_dz_m','Q_bias'],
  byFrame((f,j,row)=>f.tensor_K?[[...row,...f.tensor_K[j],...f.principal_K[j],f.effective[j]>1+1e-9?f.anisotropy[j]:'',f.effective[j],f.temperature_se_K[j]??'',...(f.B_T?.[j]??['','','']),f.parallel_Pa?.[j]??'',f.perpendicular_Pa?.[j]??'',f.pic_seed??'',f.pic_initial_seed??'',f.agyrotropy_Q?.[j]??'',f.cells[j][6],...(f.base_m??['','','']),f.Q_bias?.[j]??'']]:[]))
 if($('ap-rate-export'))$('ap-rate-export').onclick=()=>csv('reaction-rates',
  [...keys,'channel','k_m3_s','SE_k_m3_s','events_m-3_s-1'],
  byFrame((f,j,row)=>(f.rates||[]).map(r=>[...row,r.channel,r.coefficient_m3s[j],r.se_m3s[j]??'',r.rate_m3s[j]])))
 if($('ap-eedf-export'))$('ap-eedf-export').onclick=()=>{
  const edges=s.records.find(r=>r.maxwell?.neutrals?.electrons?.frames).maxwell.neutrals.electrons.edges_eV
  const bins=edges.length?[0,...edges].flatMap((x,b)=>['count','J'].map(t=>t+'_'+x+'_'+(edges[b]??'inf')+'_eV')):[]
  csv('electrons-amr',['window','step','time_s','x_m','y_m','z_m','dx_m','dy_m','dz_m','electrons','ux_ms','uy_ms','uz_ms','Te_K',...bins],
   s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.electrons?.frames||[]).flatMap(f=>f.cells.map(row=>[i+1,f.step,f.time_s,...row]))))
 }
 if($('ap-photo-export'))$('ap-photo-export').onclick=()=>csv('photoelectrons',
  ['window','gas','low_eV','high_eV','electrons','kinetic_J'],photoRows(s))
 if($('ap-spectrum-export'))$('ap-spectrum-export').onclick=()=>csv('gas-spectrum',
  ['window','source_line','wavenumber_cm_inverse','escaped_photons'],
  s.records.flatMap(({maxwell:m},i)=>{
   const d=m?.neutrals?.redistribution
   return (d?.transfer||[]).flatMap((_,j)=>lineRows(d,j).map(v=>[i+1,j+1,...v]))
  }))
 if($('ap-gas-export'))$('ap-gas-export').onclick=()=>csv('gas-3d',
  ['window','gas','x_m','y_m','z_m','dx_m','dy_m','dz_m','n_m3','vx_ms','vy_ms','vz_ms','T_K','P_Pa'],
  s.records.flatMap(({maxwell:m},i)=>(m?.neutrals?.components||[]).flatMap(c=>c.fields.map((v,j)=>[i+1,c.gas,...m.cells[j],...v]))))
 if(s.records[0].maxwell)$('ap-fields-export').onclick=()=>csv('fields-3d',
 ['window',...(s.records[0].maxwell.cells?['x_m','y_m','z_m','dx_m','dy_m','dz_m']:['ix','iy','iz']),'Ex_Vm','Ey_Vm','Ez_Vm','Bx_T','By_T','Bz_T','Jx_Am2','Jy_Am2','Jz_Am2','Sx_Wm2','Sy_Wm2','Sz_Wm2','rho_Cm3',...(s.records[0].maxwell.cells?['rho_pic_Cm3','ne_pic_m3','ni_pic_m3']:[])],
 s.records.flatMap(({maxwell:m},i)=>{
  if(m.cells)return m.fields.map((v,j)=>[i+1,...m.cells[j],...v])
  const [,ny,nx]=m.shape
  return m.fields.map((v,j)=>[i+1,j%nx,Math.floor(j/nx)%ny,Math.floor(j/(nx*ny)),...v])
 }))
 const paths=s.paths
 $('ap-path-export').disabled=!paths.length
 $('ap-path-export').onclick=()=>csv('tracers',['shot','time_ns','id','x_um','y_um','z_um','active'],
   paths.flatMap(([t,xyz,live])=>xyz.map((p,i)=>[s.track_shot,t,i+1,...p,+live[i]])))
 return sets
}
