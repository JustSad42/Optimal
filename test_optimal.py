import unittest
from vod import canonical_link, stamp
from Optimal import burst_trade, recover_gear, menu_visible, split_events, merge_fights, fight_result, threading

import numpy as np
from Optimal import opportunities, fiora_slot, e_icon, clock_review, clock_warning, overhead_level, disputed_hits, steer, vital_bonus, route_sample, camera_step, path_test, Speeds, build_db, catalog, score, cv


class VodTests(unittest.TestCase):
    def test_single_video(self):
        self.assertEqual(canonical_link('https://youtu.be/ABCDEFGHIJK?t=12')[1],'yt-ABCDEFGHIJK')
        self.assertEqual(canonical_link('https://www.youtube.com/watch?v=ABCDEFGHIJK&list=foo')[0],
                         'https://www.youtube.com/watch?v=ABCDEFGHIJK')
        self.assertEqual(canonical_link('https://www.twitch.tv/videos/123?t=1h')[1],'tw-123')
        self.assertEqual(canonical_link('https://twitch.tv/user/clip/Example-id')[1],'clip-Example-id')

    def test_reject_other_sources(self):
        for url in ('file:///tmp/test','https://twitch.tv.evil/videos/123','https://www.youtube.com/playlist?list=123',
                    'https://evil@youtu.be/ABCDEFGHIJK','https://www.twitch.tv/livechannel'):
            with self.assertRaises(ValueError):canonical_link(url)

    def test_full_duration_and_padding(self):
        self.assertEqual(merge_fights([1,2,90,3601,3602],3603),[(0,4.5),(3598.5,3603)])
        self.assertEqual(stamp(3601.5),'01:00:01')
        self.assertEqual(merge_fights([],100),[])

    def test_split_edit(self):
        spans=split_events([2,3,5,6],[(3,60),(3.3,60),(4,130),(4.3,130)],10)
        self.assertEqual(spans,[(0,4),(4,8.5)])

    def test_burst_on_reappearance(self):
        previous=[(1.,(600,270,55))]
        self.assertTrue(burst_trade(previous,1.66,(605,270,25),(580,390,80)))
        self.assertFalse(burst_trade(previous,2.,(605,270,25),(580,390,80)))
        self.assertFalse(burst_trade(previous,1.66,(390,270,25),(580,390,80)))

    def test_menu(self):
        frame=np.full((1080,1920,3),(37,30,15),np.uint8)
        self.assertTrue(menu_visible(frame))
        self.assertFalse(menu_visible(frame+60))

    def test_covered_item(self):
        rows=[(i,3,('Sword',),None,False) for i in range(5)]
        rows.append((5,3,('?',),None,False))
        self.assertEqual(recover_gear(rows)[5][2],('Sword',))
        rows.append((6,3,('Axe',),None,False))
        self.assertEqual(recover_gear(rows)[5][2],('?',))

    def test_unscorable(self):
        from unittest.mock import patch
        with patch('Optimal.auto_scan',side_effect=ValueError('no speed')):
            r=fight_result('clip',0,(1,10),threading.Event())
            self.assertIsNone(r['extra'])
            self.assertEqual(r['report'],'no speed')

class MovementTests(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((121, 21))
        self.data[:, 0] = np.arange(121) / 20
        self.data[:, 7:13] = [450, 200, 76, 380, 200, 66]
        self.data[:, 18] = -5
        self.data[58:61, 18] = 0  # Observed stop before the original impact at 3s.
        self.data[:, 20] = 1
        self.actual = [1, 3, 5]
        self.proposal = [1, 2, 4, 5]
        self.model = Speeds([(0, 1.)])

    def simulate(self, recovery=1):
        return path_test(self.data, self.actual, self.proposal, self.model, 190, recovery)

    def test_follow_camera_and_freed_windup(self):
        self.assertAlmostEqual(self.simulate()['net'], 13.793, places=3)
        self.assertAlmostEqual(self.simulate(0)['net'], 27.586, places=3)
        self.assertFalse(self.simulate()['failed'])

    def test_stationary_champion_panning_camera(self):
        self.data[:, 18] = -5
        self.data[:, 7] -= np.arange(121)*5
        self.data[:, 10] -= np.arange(121)*5
        self.assertAlmostEqual(self.simulate()['lost'], 0)

    def test_tracking_loss_abstains(self):
        self.data[:, 20] = 0
        self.assertIsNone(self.simulate())

    def test_vital_crossing(self):
        self.data[83:100, 13] = 1
        self.data[:, 10] = 423
        self.data[:, 11] = 193
        self.assertTrue(any('right' in x for x in self.simulate(0)['failed']))
        self.assertFalse(self.simulate(1)['failed'])

    def test_detour_and_stop(self):
        move=np.array([10.,0.])
        unit=np.array([7.,0.])
        step,blocked=steer(move,move,[(unit,unit)],4.)
        self.assertTrue(blocked)
        self.assertGreater(abs(step[1]),0)
        self.assertLessEqual(np.linalg.norm(step),10.00001)
        self.assertGreaterEqual(min(np.linalg.norm(unit-step*t) for t in np.linspace(0,1,101)),4)
        stopped,_=steer(move*0,move,[(unit,unit)],4.)
        np.testing.assert_array_equal(stopped,[0,0])

    def test_crossing_unit(self):
        move=np.array([10.,0.])
        self.assertTrue(steer(move,move,[(np.array([5.,6.]),np.array([5.,-6.]))],2.)[1])

    def test_minion_filter(self):
        f=np.zeros((1080,1920,3),np.uint8)
        f[300:303,780:832]=f[430:433,780:832]=(90,75,190)
        row=[0]*6+[450,200,76,380,200,66]
        sample=route_sample(f,row,None)
        self.assertEqual(sample[1:3],[478,261])
        self.assertEqual(sample[3:],[-1]*22)

    def test_vital_decay(self):
        self.assertEqual(vital_bonus(0,0),.2)
        self.assertAlmostEqual(vital_bonus(.925,3),.25)
        self.assertEqual(vital_bonus(1.85,2),0)
        self.data[83:100,13]=1
        z=self.simulate()
        self.assertEqual(len(z['procs']),1)
        self.assertAlmostEqual(z['net'],13.793,places=3)

    def test_clock_consensus(self):
        readings=[(i/10,59+i//10) for i in range(60)]
        readings[14]=(1.4,300)
        self.assertEqual(clock_warning(readings),'')
        self.assertEqual(clock_warning([(1,None),(2,None)]),'')
        jumps,spans=clock_review(readings+[(6+i/10,30+i//10) for i in range(30)])
        self.assertEqual(jumps,[6.])
        self.assertEqual(len(spans),2)

    def test_seek_and_pause(self):
        self.assertTrue(clock_warning([(i/10,100) for i in range(40)]))
        self.assertTrue(clock_warning([(i/10,100+i//2) for i in range(40)]))

    def test_conflicting_damage(self):
        trace=[(t,label,True,7,170,6) for t,label in [(1.2,'close'),(2,'close'),(2.5,'Q?')]]
        self.assertEqual(disputed_hits([1,3],trace),[2])
        self.assertEqual(disputed_hits([1,2,3],trace),[])

    def test_overhead_level(self):
        self.assertIsNone(overhead_level(np.zeros((1080,1920,3),np.uint8),[0]*9))

    def test_impossible_efficiency(self):
        with self.assertRaisesRegex(ValueError,'Efficiency withheld'):
            opportunities(self.data,[1.,1.3,1.7],self.model,[])

    def test_compact_hud(self):
        frame=np.zeros((1080,1920,3),np.uint8)
        self.assertLess(fiora_slot(frame)[0],.8)
        frame[995:1030,897:932]=cv.resize(e_icon(),(35,35))
        confidence,scale=fiora_slot(frame)
        self.assertGreater(confidence,.8)
        self.assertEqual(scale,.90)

    def test_camera_optical_flow(self):
        rng = np.random.default_rng(1)
        f = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        last, _ = camera_step(None, f)
        _, (dx,dy,q) = camera_step(last, np.roll(f,10,axis=1))
        self.assertGreater(q,.35)
        self.assertAlmostEqual(dx,10,delta=1)
        self.assertAlmostEqual(dy,0,delta=1)

    def test_control_during_windup(self):
        self.data[39,15] = 1
        self.assertTrue(self.simulate()['failed'])

    def test_catalog_and_e(self):
        self.assertIn('Fiora', catalog())
        self.assertAlmostEqual(build_db()[0]['Fiora'][0], .69)
        rates = Speeds([(0, .7)], [(.2, 1)])
        ideal,_ = score(0,4,rates,[(0,4)],[],[])
        self.assertAlmostEqual(ideal[2]-ideal[1], 1/1.045)
        self.assertAlmostEqual(ideal[3]-ideal[2], 1/.7)


if __name__ == '__main__':
    unittest.main()
